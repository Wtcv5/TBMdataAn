"""Standalone figures for the frozen TBM5/6 suite."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEST=Path(__file__).resolve().parent/'outputs/twin56_regime_v1'
DIRECTIONS=['TBM5_to_TBM6','TBM6_to_TBM5']


def main():
    folder=DEST/'figures';folder.mkdir(exist_ok=True)
    s=pd.read_csv(DEST/'summary.csv');c=pd.read_csv(DEST/'comparisons.csv');f=pd.read_csv(DEST/'factorial_interaction.csv')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for row,direction in enumerate(DIRECTIONS):
        for col,group in enumerate(['target_validation','target_evaluation']):
            ax=axes[row,col]
            for model in ['P','G0','G1','GS','R0','R1']:
                q=s[s.direction.eq(direction)&s.group.eq(group)&s.regime.eq('all')&s.model.eq(model)].sort_values('budget')
                ax.errorbar(q.budget,q.MAE,yerr=q.MAE_seed_std.fillna(0),marker='o',capsize=2,label=model)
            ax.set_xscale('log');ax.set_xticks([100,500,1000],['100','500','1000']);ax.set_title(direction+' / '+group)
            ax.set_ylabel('Raw torque MAE; bars = seed SD');ax.set_xlabel('Target training labels (+1000 validation)');ax.legend(ncol=3)
    fig.savefig(folder/'budget_mae.png',dpi=170);plt.close(fig)
    refs=['G1','GS','R_reset','R_perm','B1','U1','N1']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,direction in zip(axes,DIRECTIONS):
        for offset,group,label,color in [(-.12,'target_validation','Validation','tab:blue'),(.12,'target_evaluation','Development','tab:orange')]:
            q=c[c.direction.eq(direction)&c.budget.eq(100)&c.group.eq(group)].set_index('reference').loc[refs]
            xx=np.arange(len(refs))+offset
            ax.vlines(xx,q.day_low,q.day_high,color=color,linewidth=1)
            ax.scatter(xx,q.gain_percent,color=color,label=label)
        ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(np.arange(len(refs)),refs,rotation=30);ax.set_title(direction+' / budget100')
        ax.set_ylabel('R1 MAE reduction vs control (%)');ax.legend()
    fig.savefig(folder/'head_and_capacity_contrasts.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,direction in zip(axes,DIRECTIONS):
        for group,label,color in [('target_validation','Validation','tab:blue'),('target_evaluation','Development','tab:orange')]:
            q=f[f.direction.eq(direction)&f.group.eq(group)].sort_values('budget')
            ax.vlines(q.budget,q.day_low,q.day_high,color=color,linewidth=1)
            ax.plot(q.budget,q.interaction,marker='o',color=color,label=label)
        ax.axhline(0,color='black',linewidth=.8);ax.set_xscale('log');ax.set_xticks([100,500,1000],['100','500','1000']);ax.set_title(direction)
        ax.set_ylabel('Factorial interaction (raw MAE units)');ax.set_xlabel('Target training labels');ax.legend()
    fig.savefig(folder/'factorial_interaction.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained');selected=[]
    for ax,direction in zip(axes,DIRECTIONS):
        mf=pd.read_csv(DEST/direction/'manifest.csv');m=mf[mf.group.eq('target_evaluation')].sort_values('array_row')
        counts=m.groupby('day',sort=True).size();day=counts[counts.eq(counts.max())].index[0];rows=m[m.day.eq(day)]
        ii=rows.array_row.to_numpy();times=pd.to_datetime(rows.query_time)
        for key,label in [('G1_b100_42','G1 transfer'),('GS_42','GS frozen'),('R1_b100_42','R1 regime transfer')]:
            p=pd.read_csv(DEST/direction/'predictions'/f'{key}.csv');p=p[p.group.eq('target_evaluation')].set_index('array_row').loc[ii]
            ax.plot(times,p.prediction,linewidth=.8,marker='.',label=label)
        ax.plot(times,p.truth,color='black',linewidth=1.2,label='Observed future torque');ax.plot(times,p.persistence,linewidth=.6,alpha=.6,label='Persistence')
        ax.set_title(f'{direction} / {day}: max query-count day, fixed seed42,budget100');ax.set_ylabel('Raw torque');ax.legend(ncol=3)
        selected.append(dict(direction=direction,day=day,budget=100,seed=42,queries=len(ii),rule='Earliest day tied for largest development query count;not chosen by model errors.'))
    fig.savefig(folder/'fixed_day_replay.png',dpi=170);plt.close(fig)
    (DEST/'figure_selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    print('Saved four frozen-suite figures and fixed-day selection metadata.')


if __name__=='__main__':main()
