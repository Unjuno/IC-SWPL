#!/usr/bin/env python3
"""Render measured stage-A controls; does not train or edit checkpoints."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
d=json.loads((P/'SUMMARY.json').read_text())
env=json.loads((P/'ENVIRONMENT.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(14,4.6))
w=np.linspace(-1.27,1.27,1000)
loss=(w*w-1)**2*(1+3*w*w)
a=axes[0];a.plot(w,loss,color='#333333',lw=2)
r=d['analytic']['first_improving_radius']
a.axvspan(-r,r,color='#c6dbe7',alpha=.5,label='No improvement possible within radius')
a.scatter([0,-1,1],[1,0,0],color=['#19658c','#e48129','#e48129'],zorder=3)
a.axhline(1,color='#777',ls='--',lw=1)
a.set(xlabel='Weight w',ylabel='One-draw loss',title='Known loss geometry',ylim=(-.03,1.25))
a.legend(fontsize=8,loc='upper center')

a=axes[1];u=np.linspace(0,1,501)
for name,color,label in [('separated_centered_narrow','#19658c','Narrow initialization'),
                          ('separated_centered_wide','#e48129','Wide initialization')]:
    with np.load(P/'checkpoints'/f'{name}_seed32.npz') as z:
        q=z['knots'][0]
    a.plot(u,np.interp(u,np.linspace(0,1,9),q),label=label,color=color,lw=2)
a.axhline(0,color='#999',lw=.8)
a.set(xlabel='Quantile probability u',ylabel='Learned weight Q(u)',title='Same bounds, different learned states',ylim=(-1.26,1.26))
a.legend(fontsize=9)

a=axes[2];c=pd.DataFrame(d['copula_results'])
for i,(column,label,color) in enumerate([
    ('independent_risk','Independent','#7d8792'),
    ('learned_risk','Learned link','#19658c'),
    ('shuffled_risk','Reversed input','#b86a49')]):
    vals=c[column].to_numpy();mid=np.median(vals)
    a.bar(i,mid,color=color,alpha=.9,width=.65)
    a.errorbar(i,mid,yerr=[[mid-vals.min()],[vals.max()-mid]],color='black',capsize=4)
    a.text(i,mid+.045,f'{mid:.3f}',ha='center')
a.axhline(8/15,ls=':',color='#e48129',label='Perfect-link analytic value: 8/15')
a.set_xticks(range(3),['Independent','Learned link','Reversed input'])
a.set(ylabel='One-draw expected squared error',title='Fixed uniform marginals',ylim=(0,2.05))
a.legend(fontsize=8,loc='upper left')
fig.suptitle('Stage A: reachability, learning, and coordinated perturbations',fontsize=15)
fig.text(.01,.025,'Dimensionless toy losses; 8 quantile intervals; 2,000 updates, 3 seeds. Copula: batch 512, test 131,072 draws/seed. Error bars: observed min-max.',fontsize=8)
fig.text(.01,.003,f"CPU {env['cpu']['cpu']}; observed {env['cpu']['observed_mhz']/1000:.3f} GHz (not fixed); FP64, one BLAS thread.",fontsize=8)
fig.tight_layout(rect=(0,.07,1,.95))
fig.savefig(P/'analytic_controls.png',dpi=160)
fig.savefig(P/'analytic_controls.svg')
