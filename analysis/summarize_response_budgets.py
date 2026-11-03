"""Plots and distribution summaries for frozen target-budget comparisons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'response_budget_v1'


def main():
    s=pd.read_csv(DEST/'summary.csv');raw=np.load(DEST/'dataset.npz');cfg=json.loads((OUT/'response_transfer_v1/data_config.json').read_text());values=[]
    for b in [100,500,1000]:
        delta=raw[f'y_{b}']*cfg['label_delta_std']+cfg['label_delta_mean']
        values.append(dict(group=f'train_{b}',n=len(delta),mean_log_increment=float(delta.mean()),median_log_increment=float(np.median(delta))))
    for group in ['target_validation','target_evaluation']:
        delta=raw[group+'_y']*cfg['label_delta_std']+cfg['label_delta_mean']
        values.append(dict(group=group,n=len(delta),mean_log_increment=float(delta.mean()),median_log_increment=float(np.median(delta))))
    pd.DataFrame(values).to_csv(DEST/'label_increment_summary.csv',index=False)
    (DEST/'figures').mkdir(exist_ok=True);fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
    names={'target_only':'Target training only','full_finetune':'Source pretrain + full tuning','head_only':'Source pretrain + head tuning','source_no_update':'Source without target updates'}
    for ax,split in zip(axes,['validation','evaluation']):
        for kind,label in names.items():
            g=s[s.model.eq(kind)&s.split.eq(split)].sort_values('budget')
            ax.errorbar(g.budget,g.MAE_mean,yerr=g.MAE_std,marker='o',capsize=3,label=label,linestyle='--' if kind=='source_no_update' else '-')
        ax.set_xscale('log');ax.set_xticks([100,500,1000],[100,500,1000]);ax.set_xlabel('Target training examples (nested, same57days)');ax.set_title(split.capitalize());ax.grid(alpha=.2)
    axes[0].set_ylabel('20s torque MAE; bars=optimizer-seed standard deviation');axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(DEST/'figures/budget_curves.png',dpi=160);plt.close(fig)
    monthly=pd.read_csv(DEST/'monthly_metrics.csv');g=monthly[monthly.budget.eq(1000)&monthly.split.eq('evaluation')].groupby(['month','model']).agg(n=('n','first'),MAE=('MAE','mean')).reset_index()
    g.to_csv(DEST/'monthly_1000_summary.csv',index=False)
    print(pd.DataFrame(values).to_string(index=False));print(g.to_string(index=False))


if __name__=='__main__':main()
