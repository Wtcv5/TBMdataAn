"""Benchmark figures without importing the Torch runtime."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'outputs/prediction_benchmarks_v1'
DIRECTIONS=['TBM10_to_TBM9','TBM9_to_TBM10']


def main():
    figs=DEST/'figures';figs.mkdir(exist_ok=True)
    s=pd.read_csv(DEST/'summary.csv');s=s[s.regime.eq('all')]
    keys=[('persistence','current')]+[(m,st) for m in ['gru','lstm'] for st in ['target_only','source_frozen','finetune']]+[(m,st) for m in ['histgb','ridge'] for st in ['target_only','source_frozen','balanced_pool']]
    fig,axes=plt.subplots(1,2,figsize=(14,8),layout='constrained')
    for ax,d in zip(axes,DIRECTIONS):
        for offset,g,label in [(-.12,'target_validation','Validation'),(.12,'target_evaluation','Development')]:
            q=s[s.direction.eq(d)&s.group.eq(g)].set_index(['model','stage'])
            rows=[q.loc[k] for k in keys]
            ax.errorbar([r.MAE for r in rows],np.arange(len(keys))+offset,xerr=[0 if pd.isna(r.MAE_seed_std) else r.MAE_seed_std for r in rows],fmt='o',capsize=2,label=label)
        ax.set_yticks(np.arange(len(keys)),[m+'/'+st for m,st in keys]);ax.invert_yaxis();ax.set_title(d)
        ax.set_xscale('log');ax.set_xlabel('Raw torque MAE (log axis); neural bars = seed SD');ax.grid(axis='x',alpha=.2);ax.legend()
    fig.savefig(figs/'benchmark_mae.png',dpi=170);plt.close(fig)
    monthly=pd.read_csv(DEST/'monthly_summary.csv')
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
    fixed=[('persistence','current'),('gru','source_frozen'),('gru','finetune'),('lstm','finetune'),('histgb','balanced_pool'),('ridge','balanced_pool')]
    for ax,d in zip(axes,DIRECTIONS):
        for m,st in fixed:
            q=monthly[monthly.direction.eq(d)&monthly.model.eq(m)&monthly.stage.eq(st)&monthly.group.eq('target_evaluation')].sort_values('month')
            ax.plot(q.month,q.MAE,marker='o',label=m+'/'+st)
        ax.set_title(d);ax.set_yscale('log');ax.set_ylabel('Development MAE (log axis)');ax.legend(ncol=3)
    fig.savefig(figs/'monthly_mae.png',dpi=170);plt.close(fig)
    selections=json.loads((DEST/'validation_selection.json').read_text())
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained');records=[]
    for ax,d,selected in zip(axes,DIRECTIONS,selections):
        assert d==selected['direction']
        m=pd.read_csv(ROOT/'outputs/power_transport_v1'/d/'manifest.csv');m=m[m.group.eq('target_evaluation')]
        counts=m.groupby('day',sort=True).size();day=counts[counts.eq(counts.max())].index[0]
        ids=m[m.day.eq(day)].array_row.to_numpy()
        name=selected['model'];stage=selected['stage'];seed=selected['single_validation_selected_seed']
        p=pd.read_csv(DEST/d/'predictions'/f'{name}_{stage}_{seed}.csv')
        q=p[p.group.eq('target_evaluation')].set_index('array_row').loc[ids];t=pd.to_datetime(q.query_time)
        ax.plot(t,q.truth,color='black',linewidth=1.2,label='Observed future torque')
        ax.plot(t,q.persistence,linewidth=.8,label='Persistence')
        ax.plot(t,q.prediction,marker='.',linewidth=.8,label=f'Validation-selected {name}/{stage}, seed {seed}')
        ax.set_title(f'{d}: {day}, largest eligible query-count day');ax.set_ylabel('Raw torque');ax.legend()
        records.append(dict(direction=d,day=day,queries=len(ids),model=name,stage=stage,seed=seed,rule='Earliest day tied for largest development query count;not chosen by error or torque magnitude.'))
    fig.savefig(figs/'validation_selected_replay.png',dpi=170);plt.close(fig)
    (DEST/'figure_selection.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Saved full benchmark, monthly, and validation-selected fixed-day replay figures.')


if __name__=='__main__':main()
