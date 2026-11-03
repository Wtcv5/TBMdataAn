"""Describe paired day-block uncertainty for fixed weighted-response models."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/'outputs'
DEST=OUT/'weighted_response_v1'
BASE=OUT/'response_transfer_v1'


def main():
    p=pd.read_csv(DEST/'predictions.csv');mf=pd.read_csv(BASE/'manifest.csv');rows=[]
    for split in ['validation','evaluation']:
        g=p[p.stage.eq('target_adapted')&p.split.eq(split)].copy();g['error']=(g.prediction-g.truth).abs()
        e=g.groupby(['array_row','model']).error.mean().unstack('model')
        days=mf[mf.group.eq('target_'+split)].sort_values('array_row').day.to_numpy();assert len(days)==len(e)
        e['day']=days;b=e.groupby('day').sum();counts=pd.Series(days).value_counts().reindex(b.index).to_numpy()
        rng=np.random.default_rng(42);sample=rng.integers(0,len(b),(1000,len(b)))
        for ref in ['full_source','conditional_source','marginal_weight','permuted_response_weight']:
            candidate=b.conditional_weight.to_numpy();reference=b[ref].to_numpy()
            skill=100*(1-candidate[sample].sum(1)/reference[sample].sum(1))
            lo,hi=np.quantile(skill,[.025,.975])
            rows.append(dict(split=split,reference=ref,days=len(b),seed_averaged_error_skill_percent=100*(1-candidate.sum()/reference.sum()),lower_percent=lo,upper_percent=hi))
    pd.DataFrame(rows).to_csv(DEST/'daily_block_intervals.csv',index=False)
    s=pd.read_csv(DEST/'summary.csv');names=['full_source','conditional_source','conditional_weight','marginal_weight','permuted_response_weight']
    labels=['Uniform5000','Hard select1000','Conditional5000','Input-weight5000','Permuted-response5000']
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,split in zip(axes,['validation','evaluation']):
        g=s[s.stage.eq('target_adapted')&s.split.eq(split)].set_index('model').loc[names]
        ax.bar(np.arange(len(names)),g.MAE_mean,yerr=g.MAE_std,capsize=3,color=['#777777','#b89369','#2a7d6b','#8babc4','#a0a0a0'])
        ax.set_xticks(np.arange(len(names)),labels,rotation=20,fontsize=8);ax.set_title(split);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Torque MAE; error bars = optimizer-seed std')
    (DEST/'figures').mkdir(exist_ok=True);fig.tight_layout();fig.savefig(DEST/'figures/weighted_response.png',dpi=160);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
