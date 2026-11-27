"""Paired exploratory comparisons; never choose checkpoints or train."""
import numpy as np, pandas as pd, json, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
METHODS=['old','temperature','warm_linear','cold_linear','factor32','factor88','cat_linear','cat32','cost32','ce32']
def main(root):
 v=json.loads((root/'verification.json').read_text());assert v['complete'];p=pd.read_csv(root/'all_results.csv');assert len(p)==100 and not p.duplicated(['task','seed','method']).any()
 o=p[p.method=='old'].set_index(['task','seed']);p=p.join(o[['iid_mse','iid_map','iid_oracle','ood_mse','ood_map']].add_prefix('old_'),on=['task','seed'])
 for metric in ('iid_mse','iid_map','ood_mse','ood_map'):p[metric+'_over_old']=p[metric]/p['old_'+metric]
 p['gap_recovery']=(p.old_iid_map-p.iid_map)/(p.old_iid_map-p.old_iid_oracle);assert np.isfinite(p.gap_recovery).all()
 for metric in ('iid_mse','iid_map','ood_mse','ood_map'):
  split=metric.split('_')[0]
  for ref in ('base','continue'):p[metric+'_over_'+ref]=p[metric]/p[split+'_'+ref]
 p.to_csv(root/'model_comparisons.csv',index=False)
 metrics=['iid_mse','iid_map','iid_oracle','ood_mse','ood_map','gap_recovery','iid_entropy','iid_oracle_accuracy']+[c for c in p if '_over_' in c]
 summary=p.groupby(['task','method'])[metrics].agg(['median','min','max']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(root/'method_summary.csv',index=False)
 comparisons=[('H1','factor32','warm_linear'),('H2','cat32','factor88'),('H3','cost32','cat32'),('H3','ce32','cat32')]+[('H4',m,ref) for m in METHODS[1:] for ref in ('old','temperature') if m!=ref]
 rows=[]
 for task in ('smooth2','switch2'):
  for seed in range(5):
   with np.load(root/'groups'/f'{task}_s{seed}.npz',allow_pickle=False) as z:
    for hyp,m,ref in comparisons:
     for split in ('iid','ood'):
      for metric in ('mse','map'):
       a=z[f'{m}_{split}_{metric}'];b=z[f'{ref}_{split}_{metric}'];d=b-a;rows.append(dict(task=task,seed=seed,hypothesis=hyp,method=m,reference=ref,split=split,metric=metric,ratio=a.mean()/b.mean(),absolute_gain=d.mean(),paired_input_se=d.std(ddof=1)/np.sqrt(len(d)),n_inputs=len(d)))
 pairs=pd.DataFrame(rows);pairs.to_csv(root/'paired_comparisons.csv',index=False);out=[]
 for key,g in pairs.groupby(['task','hypothesis','method','reference','split','metric']):
  assert len(g)==5;im=int((g.ratio<=.95).sum());de=int((g.ratio>=1.05).sum());gain=g.absolute_gain.median();decision='PASS' if im>=4 and gain>=1e-4 else 'FAIL' if de>=4 and gain<=-1e-4 else 'UNCERTAIN'
  out.append(dict(zip(['task','hypothesis','method','reference','split','metric'],key),n_seeds=5,ratio_median=g.ratio.median(),ratio_min=g.ratio.min(),ratio_max=g.ratio.max(),wins=int((g.ratio<1).sum()),five_pct_improved=im,five_pct_degraded=de,absolute_gain_median=gain,seed_se=g.absolute_gain.std(ddof=1)/np.sqrt(5),input_se_median=g.paired_input_se.median(),decision=decision))
 results=pd.DataFrame(out);results.to_csv(root/'hypotheses.csv',index=False)
 print(results[(results.reference=='old')&(results.split=='iid')].to_string(index=False));print('H1-H3',results[(results.hypothesis!='H4')&(results.split=='iid')].to_string(index=False));print('OOD',results[(results.reference=='old')&(results.split=='ood')&(results.metric=='mse')].to_string(index=False))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=ROOT);main(a.parse_args().out)
