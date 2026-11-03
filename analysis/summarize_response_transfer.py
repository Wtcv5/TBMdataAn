"""Publish fixed-budget response results without loading or changing networks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEST=Path(__file__).resolve().parent/'outputs/response_transfer_v1'


def main():
    m=pd.read_csv(DEST/'metrics.csv');p=pd.read_csv(DEST/'predictions.csv');mf=pd.read_csv(DEST/'manifest.csv')
    best=m[m.model.eq('transfer_full')&m.split.eq('validation')].sort_values(['MAE','seed']).iloc[0];seed=int(best.seed)
    selection=dict(model='transfer_full',seed=seed,selected_by='validation raw torque MAE only; tie lower seed',checkpoint=f'models/transfer_full_{seed}.pt',
                   task='20..25s future torque from four observed past/current states and known commands; separate from5m task')
    (DEST/'replay_model.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    replay=p[p.model.eq('transfer_full')&p.seed.eq(seed)].copy();metadata=mf[mf.group.isin(['target_validation','target_evaluation'])].copy();metadata['split']=metadata.group.str.removeprefix('target_')
    replay=replay.merge(metadata[['split','array_row','query_time','label_time','day','source_id']],on=['split','array_row'],validate='one_to_one');replay.to_csv(DEST/'selected_replay.csv',index=False)
    intervals=pd.read_csv(DEST/'daily_block_intervals.csv');counts=mf.groupby('group').size().to_dict();summaries=[]
    for (kind,run,split),g in p.groupby(['model','seed','split']):
        e=g.prediction-g.truth;y=g.truth
        summaries.append(dict(model=kind,seed=run,split=split,MAE=float(e.abs().mean()),RMSE=float(np.sqrt(np.mean(e**2))),
                              signed_bias=float(e.mean()),R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),zero_label_count=int(y.eq(0).sum())))
    pd.DataFrame(summaries).to_csv(DEST/'absolute_metrics.csv',index=False)
    summary=m[m.split.eq('evaluation')].groupby('model').agg(MAE=('MAE','mean'),std=('MAE','std')).reindex(['target_only_full','transfer_full','target_only_no_commands','transfer_no_commands','transfer_shuffled_commands'])
    baseline=(replay[replay.split.eq('evaluation')].persistence-replay[replay.split.eq('evaluation')].truth).abs().mean()
    (DEST/'figures').mkdir(exist_ok=True);fig,ax=plt.subplots(figsize=(9,4.5))
    labels=['Target only\nwith commands','Transfer\nwith commands','Target only\nno commands','Transfer\nno commands','Transfer\nshuffled source commands']
    ax.bar(np.arange(len(summary)),summary.MAE,yerr=summary['std'],capsize=4,color=['#999999','#2a7d6b','#bbbbbb','#4c97a8','#b89068'])
    ax.axhline(baseline,color='black',linestyle='--',lw=1,label=f'Persistence MAE {baseline:.2f}')
    ax.set_xticks(np.arange(len(summary)),labels,fontsize=8);ax.set_ylabel('20s target torque MAE (original units)');ax.set_title('100 target training labels; five optimizer seeds')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(DEST/'figures/response_transfer_mae.png',dpi=160);plt.close(fig)
    print('SELECTION',selection);print('PERSISTENCE',baseline);print('COUNTS',counts);print(intervals.to_string(index=False))


if __name__=='__main__':main()
