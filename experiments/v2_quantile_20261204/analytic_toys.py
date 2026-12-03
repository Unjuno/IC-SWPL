#!/usr/bin/env python3
"""Independent exact-risk and learning controls for IC-SWPL v2 stage A.

This file does not import core_v2.py. Quantile spacings implement the same
10-softmax-spacings / 9-knots family, allowing independent validation.
All losses are expectations of a single sampled weight prediction.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'analytic'
K = 8
NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)
NODES = (NODES+1)/2
WEIGHTS = WEIGHTS/2
SEEDS = [31,32,33]
STEPS = 2000
CONVEX = np.polynomial.Polynomial([0.,0.,1.])
SEPARATED = np.polynomial.Polynomial([1.,0.,1.,0.,-5.,0.,3.])


def asymmetric_loss(x):
    # (w*w-1)^2 + .2*(w-x)^2, x in {-1,+1}.
    return np.polynomial.Polynomial([1.2,-.4*x,-1.8,0.,1.])


def raw_for_uniform(cap, halfwidth):
    ratio=halfwidth/cap
    assert 0 < ratio < 1
    return np.log(np.r_[(1-ratio)/2,np.full(K,ratio/K),(1-ratio)/2])


def knots_from_raw(raw, cap, symmetry='free'):
    p=softmax(raw)
    q=-cap+2*cap*np.cumsum(p)[:K+1]
    if symmetry=='centered':q=.5*(q-q[::-1])
    elif symmetry=='free_center':q=.5*(q[0]+q[-1])+.5*(q-q[::-1])
    elif symmetry!='free':raise ValueError(symmetry)
    return q,p


def knot_gradient_to_raw(gq,p,cap,symmetry='free'):
    if symmetry=='centered':gq=.5*(gq-gq[::-1])
    elif symmetry=='free_center':
        total=gq.sum()
        gq=.5*(gq-gq[::-1]);gq[0]+=.5*total;gq[-1]+=.5*total
    gp=np.r_[2*cap*np.cumsum(gq[::-1])[::-1],0.]
    return p*(gp-np.dot(gp,p))


def exact_risk_and_knot_gradient(q,polynomial):
    points=q[:-1,None]*(1-NODES)+q[1:,None]*NODES
    risk=float(np.sum(polynomial(points)*WEIGHTS)/K)
    d=polynomial.deriv()(points)*WEIGHTS/K
    g=np.zeros(K+1)
    g[:-1]+=np.sum(d*(1-NODES),axis=1)
    g[1:]+=np.sum(d*NODES,axis=1)
    return risk,g


def analytic_polynomial_integral(q,polynomial):
    anti=polynomial.integ();result=0.
    for a,b in zip(q[:-1],q[1:]):
        result+=float((anti(b)-anti(a))/(b-a) if b-a>1e-8 else polynomial((a+b)/2))/K
    return result


def low_loss_probability(q,poly,threshold):
    roots=(poly-threshold).roots()
    real=sorted(float(z.real) for z in roots if abs(z.imag)<1e-8)
    answer=0.
    for a,b in zip(q[:-1],q[1:]):
        if b-a<1e-13:
            answer+=float(poly((a+b)/2)<=threshold)/K
            continue
        cuts=[a]+[r for r in real if a<r<b]+[b]
        answer+=sum((v-u) for u,v in zip(cuts[:-1],cuts[1:])
                    if poly((u+v)/2)<=threshold)/(K*(b-a))
    return float(answer)


def raw_objective(raw,cap,polynomials,symmetry,shared):
    value=0.;grad=np.zeros_like(raw)
    for i,poly in enumerate(polynomials):
        j=0 if shared else i
        q,p=knots_from_raw(raw[j],cap,symmetry)
        loss,gq=exact_risk_and_knot_gradient(q,poly)
        value+=loss/len(polynomials)
        grad[j]+=knot_gradient_to_raw(gq,p,cap,symmetry)/len(polynomials)
    return float(value),grad


def acceptance():
    rng=np.random.default_rng(9317)
    rows=[]
    for symmetry in ['free','centered','free_center']:
        raw=raw_for_uniform(1.25,.8)+rng.normal(0,.25,K+2)
        q,p=knots_from_raw(raw,1.25,symmetry)
        exact,gq=exact_risk_and_knot_gradient(q,SEPARATED)
        integral=analytic_polynomial_integral(q,SEPARATED)
        g=knot_gradient_to_raw(gq,p,1.25,symmetry)
        numeric=[]
        for j in range(len(raw)):
            plus=raw.copy();minus=raw.copy();plus[j]+=1e-5;minus[j]-=1e-5
            fp=exact_risk_and_knot_gradient(knots_from_raw(plus,1.25,symmetry)[0],SEPARATED)[0]
            fm=exact_risk_and_knot_gradient(knots_from_raw(minus,1.25,symmetry)[0],SEPARATED)[0]
            numeric.append((fp-fm)/2e-5)
        err=float(np.max(np.abs(g-numeric)))
        assert err<1e-7 and abs(exact-integral)<1e-10
        assert np.all(np.diff(q)>0) and np.max(np.abs(q))<=1.25+1e-14
        if symmetry=='centered':assert abs(np.mean((q[:-1]+q[1:])/2))<1e-14
        rows.append(dict(symmetry=symmetry,gradient_error=err,
                         quadrature_vs_antiderivative=abs(exact-integral)))
    eps=rng.normal(size=(2048,2));g=rng.normal(size=2048)
    x=np.where(np.arange(2048)%2,1.,-1.);beta=.41
    loss,grad,_,_=copula_loss_gradient(beta,eps,g,x)
    fp=copula_loss_gradient(beta+1e-5,eps,g,x)[0]
    fm=copula_loss_gradient(beta-1e-5,eps,g,x)[0]
    copula_err=abs(grad-(fp-fm)/2e-5)
    assert copula_err<1e-7
    return dict(passed=True,quantile_cases=rows,copula_gradient_error=copula_err,
                note='Independent deterministic quadrature and supplied-noise finite differences; not a neural-network core acceptance test.')


def fit_quantiles(name,seed,cap,halfwidth,polys,symmetry='free',shared=False):
    start=time.perf_counter();rng=np.random.default_rng(seed)
    rows=1 if shared else len(polys)
    initial=np.tile(raw_for_uniform(cap,halfwidth),(rows,1))+rng.normal(0,.03,(rows,K+2))
    raw=initial.copy();m=np.zeros_like(raw);v=np.zeros_like(raw);history=[]
    for step in range(STEPS+1):
        loss,grad=raw_objective(raw,cap,polys,symmetry,shared)
        if step%100==0:history.append([step,loss])
        if step==STEPS:break
        lr=.003+(.03-.003)*.5*(1+math.cos(math.pi*step/STEPS))
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        raw-=lr*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
    metrics=[]
    qs=[]
    for i,poly in enumerate(polys):
        q,_=knots_from_raw(raw[0 if shared else i],cap,symmetry);qs.append(q)
        risk,_=exact_risk_and_knot_gradient(q,poly)
        mean=float(np.mean((q[:-1]+q[1:])/2))
        second=exact_risk_and_knot_gradient(q,CONVEX)[0]
        metrics.append(dict(condition=i,risk=risk,mean=mean,variance=second-mean**2,
            low_loss_probability=low_loss_probability(q,poly,.1),
            largest_abs_knot=float(np.max(np.abs(q))),
            shape_asymmetry=float(np.max(np.abs(q+q[::-1]-q[0]-q[-1])))))
    final=float(np.mean([a['risk'] for a in metrics]))
    baseline=float(np.mean([p(0) for p in polys]))
    shuffled=None
    if len(polys)==2 and not shared:
        shuffled=float(np.mean([exact_risk_and_knot_gradient(qs[1-i],p)[0]
                                 for i,p in enumerate(polys)]))
    ident=f'{name}_seed{seed}'
    np.savez_compressed(OUT/'checkpoints'/f'{ident}.npz',initial_raw=initial,final_raw=raw,
        adam_m=m,adam_v=v,history=np.asarray(history),knots=np.asarray(qs),
        metadata=np.array(json.dumps(dict(name=name,seed=seed,cap=cap,halfwidth=halfwidth,
             symmetry=symmetry,shared=shared,steps=STEPS,source_sha256=source_hash()))))
    row=dict(name=name,seed=seed,cap=cap,initial_halfwidth=halfwidth,symmetry=symmetry,
        shared=shared,trainable_parameters=raw.size,steps=STEPS,initial_risk=history[0][1],
        final_risk=final,baseline_risk=baseline,ratio_to_baseline=final/baseline if baseline else None,
        low_loss_probability=float(np.mean([a['low_loss_probability'] for a in metrics])),
        shuffled_risk=shuffled,mean_abs_weight=float(np.mean([abs(a['mean']) for a in metrics])),
        variance=float(np.mean([a['variance'] for a in metrics])),
        wall_seconds=time.perf_counter()-start,details=metrics)
    print(json.dumps({'complete':name,'seed':seed,'final_risk':final}),flush=True)
    return row


def copula_loss_gradient(beta,eps,g,x):
    den=math.sqrt(1+beta*beta)
    signs=np.column_stack((np.ones(len(x)),x))
    z=(eps+beta*signs*g[:,None])/den
    w=2*ndtr(z)-1
    dz=(signs*g[:,None]-beta*eps)/(den**3)
    dw=2*np.exp(-.5*z*z)/math.sqrt(2*math.pi)*dz
    prediction=w[:,0]*w[:,1]
    error=prediction-x
    derivative=dw[:,0]*w[:,1]+w[:,0]*dw[:,1]
    return float(np.mean(error**2)),float(np.mean(2*error*derivative)),w,error**2


def fit_copula(seed):
    start=time.perf_counter();rng=np.random.default_rng(1000+seed)
    beta=.2;m=0.;v=0.;history=[]
    for step in range(1,STEPS+1):
        eps=rng.normal(size=(512,2));g=rng.normal(size=512)
        x=np.where(rng.integers(2,size=512),1.,-1.)
        loss,grad,_,_=copula_loss_gradient(beta,eps,g,x)
        lr=.003+(.03-.003)*.5*(1+math.cos(math.pi*(step-1)/STEPS))
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        beta-=lr*(m/(1-.9**step))/(math.sqrt(v/(1-.999**step))+1e-8)
        if step%100==0:history.append([step,loss,beta])
    final_training_rng=rng.bit_generator.state
    rng=np.random.default_rng(10000+seed);n=131072
    eps=rng.normal(size=(n,2));g=rng.normal(size=n)
    x=np.where(np.arange(n)%2,1.,-1.)
    learned,_,weights,losses=copula_loss_gradient(beta,eps,g,x)
    independent,_,iw,iloss=copula_loss_gradient(0.,eps,g,x)
    shuffled,_,_,sloss=copula_loss_gradient(beta,eps,g,-x)
    # Re-evaluate target x after changing only the conditioning sign.
    sw=copula_loss_gradient(beta,eps,g,-x)[2]
    shuffled=float(np.mean((sw[:,0]*sw[:,1]-x)**2))
    gain=iloss-losses
    row=dict(name='copula_input_sign',seed=seed,steps=STEPS,train_batch=512,
        trainable_parameters=1,initial_beta=.2,final_beta=beta,
        latent_abs_correlation=beta*beta/(1+beta*beta),
        learned_risk=learned,independent_risk=independent,shuffled_risk=shuffled,
        paired_gain=float(gain.mean()),paired_mc_se=float(gain.std(ddof=1)/math.sqrt(n)),
        low_loss_probability=float(np.mean(losses<=.1)),
        independent_low_loss_probability=float(np.mean(iloss<=.1)),
        marginal_means=weights.mean(axis=0).tolist(),
        marginal_second_moments=(weights**2).mean(axis=0).tolist(),
        evaluation_draws=n,wall_seconds=time.perf_counter()-start)
    np.savez_compressed(OUT/'checkpoints'/f'copula_seed{seed}.npz',beta=beta,history=np.asarray(history),
        epsilon=eps,common_g=g,input=x,learned_losses=losses,independent_losses=iloss,
        final_adam_m=m,final_adam_v=v,final_training_rng=np.array(json.dumps(final_training_rng)),
        metadata=np.array(json.dumps({'source_sha256':source_hash(),'seed':seed,'steps':STEPS})))
    print(json.dumps({'complete':'copula_input_sign','seed':seed,'risk':learned}),flush=True)
    return row


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def write_findings(analysis,quantile,copula):
    frame=pd.DataFrame(quantile)
    rows=[]
    for name,g in frame.groupby('name',sort=False):
        rows.append(f'|{name}|{g.final_risk.median():.6g} [{g.final_risk.min():.6g}–{g.final_risk.max():.6g}]|{g.low_loss_probability.median():.4f}|')
    cf=pd.DataFrame(copula)
    text=f'''# Stage A：解析的対照と分布学習

実施日2026-12-04 JST。新しい8区間分位点分布とGaussian copulaについて、手で構成した対照、解析的な不可能範囲、実際の最適化を分けて調べた。ニューラルネットワーク本体の性能実験ではない。

## 1. 実装と学習の範囲

分位点は、10個のsoftmax間隔から9個の内側節点を作る。両端点を最大上限に固定しない。したがって分布の広がりを縮められる。区分線形分位点は区間ごとの確率質量が1/8なので、任意の多峰分布を厳密に表せるわけではない。対称・非対称とも一点へ近づけられるため、非対称な谷を置くだけで非対称分布の優位が保証されるわけでもない。

スカラー分布の学習は正確な多項式期待損失に対するAdam 2000更新。積モデルの相関学習は、毎更新512個の新しい乱数によるAdam 2000更新。seedは31,32,33。どちらも一回抽出の損失を最適化しており、予測のアンサンブルは使わない。最終状態を採点し、テストで学習時点を選んでいない。

## 2. 変数表

|記号|意味・定義|SI単位|範囲・前提|型|
|---|---|---|---|---|
|w|基準0から変化する重み|1|実数|スカラー|
|c|重みの絶対上限|1|正|スカラー|
|V|分離した谷を持つ損失|1|(w²−1)²(1+3w²)|関数|
|r_*|Vが基準1より低くなり得る最小半径|1|sqrt((5−sqrt(13))/6)|正スカラー|
|q_k|分位点節点|1|−c<q_0<…<q_8<c|実スカラー|
|k|節点添字|1|0〜8|整数|
|Q|qを線形補間する分位点関数|1|一様な分位点座標上で補間|関数|
|u|分位点の抽出乱数|1|0〜1の一様分布|確率スカラー|
|x|二つの入力条件|1|−1または+1、等確率|スカラー|
|L_x|非対称谷の損失|1|(w²−1)²+0.2(w−x)²|関数|
|w_1,w_2|積モデルの重み|1|各周辺分布は一様[−1,1]|確率スカラー|
|E|期待値演算|1|示した乱数分布について積分|演算子|
|p|低損失到達率|1|損失0.1以下の確率|確率|

## 3. 可到達性の解析

V(0)=1、V'(0)=0、V''(0)=2>0であり、0は厳密な局所最小。一方V(±1)=0。差は V(w)−1=w²(3w⁴−5w²+1)。w²について二次式を解くと、小さい根は(5−sqrt(13))/6である。したがって |w|≤r_* では V(w)≥1。ここに支持を持つどの確率分布でも期待損失は1以上であり、確率的な手法でも範囲制約を超えて改善することはできない。

数値では r_*={analysis['first_improving_radius']:.12f}。この半径はtoy座標の絶対値であり、層RMSの1%や5%というニューラルネットワークの相対幅とは同じでない。

一方、節点を[-1,-.99,-.98,-.97,0,.97,.98,.99,1]とすると、連続で平均ゼロの分布になる。その期待損失は{analysis['constructed_multimodal_risk']:.9f}、損失0.1以下の確率は{analysis['constructed_low_loss_probability']:.6f}。よって良い分布の存在は確認できる。これは学習による到達の証明とは分ける。

各分位点区間でQは一次式、Vは6次式なので、8点Gauss–Legendre積分は浮動小数点誤差を除き正確。独立な多項式原始関数による積分と照合した。

## 4. 実際に学習した結果

|設定|最終期待損失：3 seed中央値 [範囲]|低損失到達率中央値|
|---|---:|---:|
{chr(10).join(rows)}

`separated_centered_*`だけは解析上の追加条件として分布平均を0に固定した。原案や主試験の必須条件ではない。初期分布の幅を変えた結果をすべて保存した。`asymmetric_free`と`asymmetric_symmetric`はともに入力ごとの平均移動を許す。後者は中心対称の形だけを制限し、ゼロ平均を要求しない。`asymmetric_unconditional`は二条件で同じ分布を使う。

## 5. 周辺分布を固定した連動の学習

出力をw1*w2、正解をxとする。二つの重みが独立なら、E[w1*w2]=0、E[w1²*w2²]=(1/3)²なので期待損失は10/9。完全に協調しw2=x*w1なら、期待損失はE[(w1²−1)²]=1/5−2/3+1=8/15。各周辺分布はどちらも一様[−1,1]であり、平均や分散は変えない。

有限なGaussian copula係数を1個学習した結果、期待損失中央値{cf.learned_risk.median():.6f} [{cf.learned_risk.min():.6f}–{cf.learned_risk.max():.6f}]。同じ周辺分布を独立化すると中央値{cf.independent_risk.median():.6f}。入力条件の符号だけを反転すると中央値{cf.shuffled_risk.median():.6f}。評価は各seed131,072抽出の対応乱数で行い、対応MC標準誤差をCSVに保存した。

これは相関の役割が既知のtoyで、相関係数を学習できたことを示す。一般モデルの精度・容量・LLMでの優位はここから結論しない。相関を作る係数は0.2から初期化した。全ゼロでは依存の変化が二次から始まるため、初期化の影響を無視できない。

## ERROR CHECK

区分線形積分、全30raw係数の中央差分、copula微分、上限、単調性、中心固定toyの平均を検査した。新しいcore実装を呼ばず独立に計算している。結果はacceptance.json。数値はすべて無次元で、重みの加算・積と各損失の尺度は整合する。実行環境と実時間はENVIRONMENT.jsonとSUMMARY.jsonに保存し、他実装との速度比較には用いない。
'''
    (OUT/'FINDINGS_JA.md').write_text(text)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--self-check-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(exist_ok=True);(OUT/'checkpoints').mkdir(exist_ok=True)
    check=acceptance();(OUT/'acceptance.json').write_text(json.dumps(check,indent=2)+'\n')
    if args.self_check_only:print(json.dumps(check));return
    started=time.perf_counter();q=np.array([-1.,-.99,-.98,-.97,0.,.97,.98,.99,1.])
    analysis=dict(first_improving_radius=math.sqrt((5-math.sqrt(13))/6),
        baseline_loss=1.,constructed_knots=q.tolist(),constructed_multimodal_risk=exact_risk_and_knot_gradient(q,SEPARATED)[0],
        constructed_low_loss_probability=low_loss_probability(q,SEPARATED,.1),
        independent_product_risk=10/9,perfectly_correlated_product_risk=8/15)
    results=[];copula=[]
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            results.append(fit_quantiles('convex',seed,1.,.4,[CONVEX]))
            results.append(fit_quantiles('separated_centered_narrow',seed,1.25,.0625,[SEPARATED],'centered'))
            results.append(fit_quantiles('separated_centered_wide',seed,1.25,1.,[SEPARATED],'centered'))
            polys=[asymmetric_loss(-1),asymmetric_loss(1)]
            results.append(fit_quantiles('asymmetric_free',seed,1.5,.3,polys))
            results.append(fit_quantiles('asymmetric_symmetric',seed,1.5,.3,polys,'free_center'))
            results.append(fit_quantiles('asymmetric_unconditional',seed,1.5,.3,polys,shared=True))
            copula.append(fit_copula(seed))
    pd.DataFrame([{k:v for k,v in r.items() if k!='details'} for r in results]).to_csv(OUT/'quantile_learning.csv',index=False)
    pd.DataFrame(copula).to_csv(OUT/'copula_learning.csv',index=False)
    cpu={}
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name') and 'cpu' not in cpu:cpu['cpu']=line.split(':',1)[1].strip()
        if line.startswith('cpu MHz') and 'observed_mhz' not in cpu:cpu['observed_mhz']=float(line.split(':',1)[1])
    env=dict(python=platform.python_version(),numpy=np.__version__,cpu=cpu,logical_cpus=os.cpu_count(),
        clock_fixed=False,dtype='float64',blas_threads=1,quantile_integration_nodes=8,
        copula_batch=512,copula_evaluation_draws=131072)
    (OUT/'ENVIRONMENT.json').write_text(json.dumps(env,indent=2)+'\n')
    summary=dict(complete=True,source_sha256=source_hash(),acceptance=check,analytic=analysis,
        quantile_trajectories=len(results),copula_trajectories=len(copula),seeds=SEEDS,
        quantile_results=results,copula_results=copula,wall_seconds=time.perf_counter()-started)
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_findings(analysis,results,copula)
    print(json.dumps({'complete':True,'trajectories':len(results)+len(copula),'wall_seconds':summary['wall_seconds']}))


if __name__=='__main__':main()
