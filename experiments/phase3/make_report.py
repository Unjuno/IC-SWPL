#!/usr/bin/env python3
"""Render the report only from completed, independently verified outputs."""
import json
from pathlib import Path
import pandas as pd

R=Path(__file__).resolve().parent

def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,row))+'|' for row in rows])

def main():
    v=json.loads((R/'verification_phase3.json').read_text())
    assert v['complete'] and v['bad_count']==0
    d=pd.read_csv(R/'all_results.csv');s=pd.read_csv(R/'summary.csv');a=pd.read_csv(R/'diagnostic_summary.csv')
    env=json.loads((R/'environment.json').read_text());run=json.loads((R/'run_summary.json').read_text())
    overview=json.loads((R/'analysis_summary.json').read_text())
    def one(comp,task,k=4,budget=2400,width=512):
        z=s[(s.comparison==comp)&(s.task==task)&(s.candidate_method=='cond')&(s.candidate_rank==k)&(s.candidate_budget==budget)&(s.width==width)&(s.candidate_cap_mode=='absolute')&(s.candidate_cap==.05)]
        assert len(z)==1
        return z.iloc[0]
    def ratio(row):return f'{row.mse_ratio_median:.4f} [{row.mse_ratio_min:.4f}, {row.mse_ratio_max:.4f}]'
    central=[]
    for comp,label in [('cond_vs_base','固定基盤'),('cond_vs_resid','同程度の追加パラメータを持つ固定残差MLP'),('cond_vs_det','別途学習した決定的制御器'),('cond_vs_MAP','同じ学習済みモデルのMAP'),('cond_vs_continue','通常の追加学習')]:
        central.append([label,ratio(one(comp,'smooth2')),ratio(one(comp,'switch2'))])
    h1=[]
    for task in ('smooth2','switch2'):
        q=one('absolute_005_vs_relative_010',task,k=2,budget=600)
        h1.append([task,ratio(q),f'{q.wins}/5',f'{q.five_pct_improved}/5',q.decision])
    directions=[]
    for task in ('smooth2','switch2'):
        for width,budget in [(32,600),(512,600),(512,2400)]:
            q=one('direction_K4_vs_K2',task,width=width,budget=budget)
            directions.append([task,width,budget,ratio(q),q.decision])
    budgets=[]
    for task in ('smooth2','switch2'):
        for k in (1,2,4):
            q=one('budget_2400_vs_600',task,k=k)
            budgets.append([task,k,ratio(q),f'{q.five_pct_improved}/5',q.decision])
    diag=[]
    for task in ('smooth2','switch2'):
        q=a[(a.task==task)&(a.width==512)&(a['rank']==4)&(a.budget==2400)].iloc[0]
        diag.append([task]+[f'{q[name+"_median"]:.4f}' for name in ('probe_box_oracle_mse_over_base','probe_oracle_over_base','probe_map_over_base','probe_mse_over_base')])
    allcounts=[]
    for name,label in [('cond_vs_base','固定基盤'),('cond_vs_resid','固定残差MLP'),('cond_vs_det','学習した決定的制御器'),('cond_vs_MAP','同じモデルのMAP'),('cond_vs_continue','通常追加学習'),('cond_vs_uncond','入力非依存分布')]:
        q=overview['all_comparisons'][name];n=sum(q['condition_decisions'].values())
        allcounts.append([label,f'{q["wins"]}/{q["seed_pairs"]}',f'{q["condition_decisions"].get("PASS",0)}/{n}',q['condition_decisions'].get('FAIL',0)])
    newpairs=pd.read_csv(R/'paired_comparisons.csv')
    newpairs=newpairs[(newpairs.candidate_origin=='phase3_new')&(newpairs.candidate_budget==600)]
    primarycounts=[]
    for name,label in [('cond_vs_base','固定基盤'),('cond_vs_det','学習した決定的制御器'),('cond_vs_MAP','同じモデルのMAP'),('cond_vs_continue','通常追加学習')]:
        q=newpairs[newpairs.comparison==name];primarycounts.append([label,f'{int(q.win.sum())}/{len(q)}'])
    rr=d[(d.method=='cond')&(d.width==512)&(d['rank']==4)&(d.cap_mode=='absolute')&(d.cap==.05)&(d.budget==2400)]
    variations=[]
    for task,g in rr.groupby('task'):
        fmt=lambda name:f'{g[name].median():.4f} [{g[name].min():.4f}, {g[name].max():.4f}]'
        variations.append([task,fmt('probe_half_rms_ratio'),fmt('probe_noise_sd_ratio'),fmt('probe_coordinate_saturation_fraction')])
    report=f'''# IC-SWPL Phase 3 実験報告

実施日：2026-11-28 JST。入力に依存する、有限状態の確率的重み摂動の事後学習を検証した探索的実験。

## 1. 〈本論〉今回の結論

**固定された基礎モデルからの改善は再確認できた。一方、推論時に抽選を残す優位性は確認できていない。**

事前に定めた最大幅512・4方向・絶対摂動上限0.05・2400更新の条件では、一回抽選の期待MSEが固定基盤に対して中央値でsmooth2は{100*(1-one('cond_vs_base','smooth2').mse_ratio_median):.2f}%、switch2は{100*(1-one('cond_vs_base','switch2').mse_ratio_median):.2f}%減少した。しかし同じ学習済みモデルのMAP、および通常の追加学習には、両課題とも5seedすべてで負けた。

**次の焦点は、基盤や候補を増やす前に、現在の候補から入力に合う状態を選べるかを調べることである。** 正解を使う診断では良い候補が既に含まれているが、その候補を未知入力から選べることはまだ示していない。

これは2種類の人工回帰課題の結果であり、言語モデルの性能、Transformerの代替、新規性、大規模化の一般則を示した実験ではない。

根拠：[全750件](all_results.csv)、[対応比較](paired_comparisons.csv)、[条件別集計](summary.csv)、[診断](diagnostics.csv)、[独立検証](verification_phase3.json)。

## 2. 何を実装・実行したか

基礎モデルは隠れ一層のtanhフィードフォワードネットワークである。入力は2変数で、隠れバイアスを含めた重みを動かす。出力重み・出力バイアスも含めて基礎モデルを固定し、入力から符号確率を決める制御器と摂動方向だけを事後学習する。通常追加学習の対照だけは、基礎モデルの全重みを更新する。

**推論時の学習、正解を使う候補選別、複数回の出力の平均化を主スコアに使っていない。** 1回だけ抽選する推論の期待損失を、全2・4・16状態の列挙で厳密に計算した。Kは共有方向の個数であり、行列ランクではない。モデルの式・変数表・単位・証明は[THEORY_JA.md](THEORY_JA.md)に記載した。

|項目|条件|
|---|---|
|課題|smooth2：滑らかな三角関数・多項式の混合、switch2：第2入力の符号で分岐する関数|
|基盤|前回選択済みの40基盤を再利用、幅8/32/128/512|
|訓練/検証|各seedで256点/512点、標準化は訓練データだけ|
|新規評価|IID8192点、分布外4096点。モデル選択に未使用|
|方向数|主に2、幅32/512・絶対幅0.05で1/4も比較|
|絶対摂動上限|各重み座標あたり0.02/0.05/0.10|
|比較する相対幅|隠れ重みと隠れバイアス全体のRMSに対する10%|
|seed|各条件で対応する5seed。データと基盤を共有|
|更新数|全新規軌道600、事前指定した幅512の110軌道を2400まで延長|
|選択|100更新ごとのvalidation最小値。長期選択にも600時点以前を含む|
|延長方式|600更新のcosine学習率周期を反復し、Adam状態とミニバッチ乱数を保持|

新たに420本の学習軌道を実行した。うち110本は延長前後の選択状態を保存したため、新規チェックポイントは530件。過去の参照モデル220件を新規評価入力で再評価し、合計750件とした。**750件を独立した750試行とは解釈しない。** 推論の単位は条件ごとの5対応seedである。

実行環境：{env['cpu']['model name']}、CPU表示約{float(env['cpu']['cpu MHz'])/1000:.2f}GHz（クロック固定なし）、FP64、Python {env['python'].split()[0]}、NumPy {env['numpy']}、SciPy {env['scipy']}、OpenBLAS0.3.30、BLAS1スレッド・学習4プロセス、バッチ64。今回の主実行は約{run['wall_seconds_including_evaluation_and_save']/60:.2f}分で、評価と保存を含む。環境間の速度比較や推論高速化の証拠としては使わない。[環境記録](environment.json)を参照。

## 3. 判定基準 H / T / D / C / U

|項目|事前指定と解釈|
|---|---|
|H1|幅512・方向数2・600更新で、絶対幅0.05が相対幅10%を改善するか|
|H2|絶対幅0.05で、4方向が2方向/1方向を改善するか|
|H3|一回抽選が、別途学習した決定的制御器や同一モデルMAPを改善するか|
|H4|幅512の指定条件で、2400更新が600更新より改善するか|
|T|2課題、各5seed、固定した全行列を完走。評価結果による条件追加・逐次停止なし|
|D|4/5seed以上がそれぞれ5%以上改善し、絶対改善中央値が0.0001以上なら探索的PASS。対称な悪化ならFAIL。それ以外UNCERTAIN|
|C|許容幅、実効更新幅、追加容量/計算量、初期摂動量、制御器、有限データ、未収束による説明が競合|
|U|入力点ごとの対応差SEとseed間変動を別に記録。包括的な合成u_cは未推定。k=2の表示は2SEであり、5seedの厳密95%区間ではない|

PASS/FAILは研究全体の合否ではなく、その指定された比較の実用差基準である。UNCERTAINも「差がないことが証明された」を意味しない。322条件の多重比較について、有意差の確証や補正済み推論は主張しない。[実験前の計画](PROTOCOL.md)。公開作業だけの変更は[配布追記](DELIVERY_ADDENDUM.md)に分離した。

## 4. 結果

### 4.1 絶対幅をそろえた効果

下表は幅512、方向数2、600更新での「絶対幅0.05のMSEを、相対幅10%のMSEで割った比」。小さい方が良い。値は5seedの中央値[最小,最大]。

{table(['課題','MSE比','改善seed','5%以上改善seed','判定'],h1)}

両課題とも改善方向は5/5で一致したが、5%の効果量基準には届かなかった。絶対幅を一定にしても、モデル幅と利得に単調な関係は成立していない。また、幅を変えると出力重みの寄与や総パラメータ数も変わるので、純粋な規模の効果を分離したとは言えない。

![絶対幅とモデル幅](absolute_scaling.png)

### 4.2 方向を増やす効果

下表は同じ絶対幅0.05での4方向/2方向のMSE比。

{table(['課題','隠れ幅','更新数','4方向/2方向','判定'],directions)}

方向数を増やすと改善する例は多いが、4方向対2方向の比較では事前のPASS基準を満たす条件はなかった。方向数増加は摂動係数、ゲート数、初期分散、学習時の状態列挙コストも変えるため、協調した乱数だけの効果とは帰属できない。

### 4.3 学習延長の効果

幅512・絶対幅0.05の確率モデルで、2400更新/600更新の比を示す。

{table(['課題','方向数','長期/短期 MSE比','5%以上改善seed','判定'],budgets)}

確率モデル30件すべてで、選択された新規IID評価誤差が減った。ただし通常追加学習も大きく改善し、確率モデルの方が強いという証拠にはならない。2400更新の全110件中{overview['selected_at_budget_end']['2400']['at_end']}件で最終更新が選ばれており、収束を証明したとは言えない。smooth2の4方向モデルは、延長によるOOD改善が1/5にとどまる。IIDの改善と外挿は分けて評価する。

![方向数と学習期間](direction_budget.png)

### 4.4 固定基盤への利得と、乱数の利得を分ける

以下は事前指定された最大幅512・4方向・絶対幅0.05・2400更新で、確率モデルのMSEを各対照で割った比。

{table(['対照','smooth2','switch2'],central)}

固定基盤に対する改善は両課題PASS。固定残差MLPに対しても改善した。一方、通常追加学習には両課題FAIL。同じモデルのMAPに対しては5seedすべてで悪化したが、4/5で5%以上という基準を満たさず判定はUNCERTAIN。学習した決定的制御器に対する平均的な小さな改善も、再現性を伴う5%利得としては未確認である。

この代表条件の保存パラメータ数は、基礎モデル2049、確率モデルと決定的制御器各8205、残差対照8206、通常追加学習2049。通常追加学習は基礎モデルを変更できるので、固定基盤という制約を外した対照である。追加パラメータ数をそろえても計算量をそろえたことにはならない。

![抽選と決定的推論の差](stochasticity.png)

全46条件230チェックポイント比較の記述集計は次のとおり。40件の相対幅の再評価と30件の延長状態を含み、独立230試行ではない。

{table(['対照','確率モデルが低MSEだった件数','PASS条件/比較条件','FAIL条件'],allcounts)}

今回新規の絶対幅条件のうち、600更新の160件だけに限定しても同じ解釈になる。

{table(['対照','確率モデルが低MSEだった件数'],primarycounts)}

入力と確率の対応をシャッフルすると、絶対幅0.05の110件すべてで悪化した。これは学習された入力依存性が利用されている証拠であるが、抽選を残す必要性の証拠ではない。

### 4.5 実際にどれほど重みが動いたか

代表条件の変動量を基礎隠れ重みRMSで割った値。飽和率は各座標の方向間絶対値和が1に1e-6以内まで達した割合で、確率が0/1に近い割合とは異なる。

{table(['課題','最大変化幅の座標RMS/基盤RMS','条件付き乱数SD/基盤RMS','座標の上限飽和率'],variations)}

絶対幅0.05は、幅512の基準重みRMSに対して約3割程度の許容幅になる。したがって「極微小な重み変更で性能が上がった」とは表現しない。入力による平均重みの移動と、同じ入力に対する抽選のばらつきも異なる量である。

## 5. 次の実験を決める診断

同じ代表条件について、固定基盤MSEを1とした値の中央値を並べる。

{table(['課題','全座標箱oracle','学習済み16状態oracle','MAP','一回抽選の期待MSE'],diag)}

**観測事実：** 現在の16状態から正解を参照して選べば、MAPより大幅に誤差を小さくできる。

**推論：** 候補生成をさらに大きくする前に、入力から候補を選ぶ制御器を調べる価値がある。

**未検証の仮説：** より表現力のある制御器や異なる学習目的によって、その隔たりを未知入力上で縮められる。

どちらのoracleも正解を用いる。従って、その数値を実際の推論性能や回収可能な利得と主張しない。候補集合の制限、制御器、訓練データ、一般化、最適化が混在する。また表は項目ごとの中央値なので、列の差を取って個別seedの差の中央値とみなしてはいけない。詳細CSVには差分の平均と中央値を両方保存した。

次段階の最小検証案は、幅512・4方向・絶対幅0.05・2400更新で得た基盤と摂動行列を固定し、現在の線形ゲート、再学習した線形ゲート、小さな非線形ゲートを同じ訓練データで比べることである。抽選とMAPを同時に評価し、別の未使用評価入力で選択の利得を確認する。この追加実験は今回まだ実行していない。

## 6. ERROR CHECK：実装と結果の検証

|項目|結果|
|---|---|
|検証対象|{v['groups']}グループ、{v['models']}保存モデル|
|独立実装の数値比較|{v['numeric_items']:,}項目、相違基準超過{v['bad_count']}件|
|保存指標/各入力損失の最大絶対差|{v['max_abs_error']:.6g}|
|validation履歴と選択時点|{v['history_checks']}件確認|
|固定基盤の変化|{v['frozen_base_max_error']}|
|過去参照の係数|{v['archived_parameter_checks']}件完全一致|
|新規再学習した600更新対照|{v['fresh_reproduction_models']}件、係数の最大差{v['fresh_reproduction_max_coefficient_error']}|
|摂動制約の最大数値超過|{v['max_bound_violation']:.6g}、許容1e-12以下|
|確率和の最大差|{v['max_probability_error']:.6g}|
|MSE分解の最大差|{v['max_decomposition_error']:.6g}|

勾配は中央差分と比較し、最大差5.82e-11未満。評価側は学習コードをimportせず、実効重み行列を状態ごとに再構成した。検証は実装と保存値の整合性を支えるもので、研究仮説の普遍的正しさを証明するものではない。

## 7. 〈応用・転用例〉

- **制御理論**：到達可能な候補の集合と、入力からその候補へ移す制御器を別に診断する。
- **数値最適化**：正規化係数を学習する方式では、許容幅が実効更新幅にも影響する。実効摂動を直接更新する対照を検討する。
- **統計的意思決定**：平均二乗誤差、失敗率、出力の多様性は異なる目的である。今回の平均MSEの結果を他の効用にそのまま移さない。

いずれも転用案であり、この実験で応用先の性能を検証したわけではない。

## 8. 再実行と資料

環境を用意して、基盤の再生成、学習、独立検証、解析の順に実行する。合成データなので外部データのダウンロードは不要。

```bash
python -m pip install -r experiments/phase3/requirements.txt
python experiments/phase3/phase2_core.py --out experiments/phase3/phase2_inputs --workers 4
python experiments/phase3/run_phase3.py --workers 4
python experiments/phase3/verify_phase3.py --workers 2
python experiments/phase3/analyze_phase3.py
python experiments/phase3/make_report.py
```

記録済みチェックポイントを入手した場合は、`groups/`と`phase2_inputs/groups/`を同じ配置に復元すれば、学習を省略して検証・解析できる。通常の再生成は同じseedを使うが、異なるライブラリやハードウェアでのビット単位の再現は保証しない。保存済みグループがあると学習スクリプトはそのグループを再利用するため、別条件の実験は別ディレクトリで行う。

|資料|内容|
|---|---|
|[PROTOCOL.md](PROTOCOL.md)|実験前の条件・仮説・停止基準|
|[THEORY_JA.md](THEORY_JA.md)|モデル式、変数表、単位、期待損失とoracleの証明|
|[all_results.csv](all_results.csv)|750件の全指標|
|[paired_comparisons.csv](paired_comparisons.csv)|1610件の対比較と入力別標準誤差|
|[summary.csv](summary.csv)|322条件の中央値、範囲、判定|
|[diagnostics.csv](diagnostics.csv)|候補集合、選択、抽選の診断|
|[verification_phase3.json](verification_phase3.json)|独立検証の集計|
|[environment.json](environment.json)|測定環境とソース/事前計画のハッシュ|

## 9. 〈次に考える問い〉

**今の16候補を固定したまま、入力だけで良い候補を選ぶ制御器を変えたら、未知入力でどこまで改善するか？**

## 〈50字超要約〉

入力依存の重み摂動は固定基盤を改善したが、抽選を残す優位性と通常追加学習への優位性は未確認。良い候補と実際の選択の間に差があり、次は制御器を切り分ける段階である。
'''
    (R/'README_JA.md').write_text(report)
    print('Wrote',R/'README_JA.md')

if __name__=='__main__':main()
