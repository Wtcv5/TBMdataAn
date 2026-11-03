"""Outcome-independent figure selection, separate from Torch runtime."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'outputs/regime_prediction_v1'
DIRECTIONS=['TBM10_to_TBM9','TBM9_to_TBM10']


def main():
    figdir=DEST/'figures';figdir.mkdir(exist_ok=True)
    s=pd.read_csv(DEST/'summary.csv')
    models=[('base','target_only','Target only'),('base','frozen','Frozen source'),('base','adapted','Fine-tuned GRU'),('bias','adapted','Group bias'),('regime','adapted','Regime head'),('random','adapted','Random groups'),('uniform','adapted','Uniform correction')]
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for ax,d in zip(axes,DIRECTIONS):
        for offset,g,label in [(-.19,'target_validation','Validation'),(.19,'target_evaluation','Development')]:
            rows=[s[s.direction.eq(d)&s['mode'].eq(m)&s.stage.eq(st)&s.group.eq(g)&s.regime.eq('all')].iloc[0] for m,st,_ in models]
            ax.bar(np.arange(len(models))+offset,[r.MAE for r in rows],width=.38,label=label,yerr=[r.MAE_seed_std for r in rows],capsize=2)
        ax.set_xticks(np.arange(len(models)),[x[2] for x in models],rotation=35,ha='right');ax.set_title(d);ax.set_ylabel('Raw torque MAE (5-seed mean)');ax.legend()
    fig.savefig(figdir/'overall_mae.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,d in zip(axes,DIRECTIONS):
        for mode,stage,label in [('base','frozen','Frozen source'),('base','adapted','Fine-tuned GRU'),('regime','adapted','Regime head')]:
            q=s[s.direction.eq(d)&s['mode'].eq(mode)&s.stage.eq(stage)&s.group.eq('target_evaluation')].set_index('regime').loc[['R1','R2','R3','R4']]
            ax.plot(q.index,q.MAE,marker='o',label=label)
        ax.set_title(d);ax.set_ylabel('Development raw torque MAE');ax.legend()
    fig.savefig(figdir/'regime_errors.png',dpi=170);plt.close(fig)
    # Pick the earliest day with maximum eligible query count, without error/label selection.
    selected=[]
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
    for ax,d in zip(axes,DIRECTIONS):
        mf=pd.read_csv(ROOT/'outputs/power_transport_v1'/d/'manifest.csv')
        m=mf[mf.group.eq('target_evaluation')].sort_values('array_row').reset_index(drop=True)
        counts=m.groupby('day',sort=True).size(); day=counts[counts.eq(counts.max())].index[0]
        sub=m[m.day.eq(day)]; ids=sub.array_row.to_numpy();times=pd.to_datetime(sub.query_time)
        truth=None
        for mode,stage,label in [('base','frozen','Frozen source'),('base','adapted','Fine-tuned GRU'),('regime','adapted','Regime head')]:
            p=pd.read_csv(DEST/d/'predictions'/f'{mode}_{stage}_42.csv')
            q=p[p.group.eq('target_evaluation')].set_index('array_row').loc[ids]
            ax.plot(times,q.prediction,marker='.',linewidth=.8,label=label)
            truth=q.truth.to_numpy()
        ax.plot(times,truth,color='black',linewidth=1.2,label='Observed future torque')
        ax.set_title(f'{d}: {day}, fixed seed42, largest query-count day');ax.set_ylabel('Raw torque');ax.legend(ncol=4)
        selected.append(dict(direction=d,day=day,seed=42,queries=len(ids),rule='Earliest day tied for largest development query count; no model errors or label magnitudes used.'))
    fig.savefig(figdir/'fixed_day_replay.png',dpi=170);plt.close(fig)
    (DEST/'figure_selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    print('Saved three figures and fixed-day selection metadata.')


if __name__=='__main__':main()
