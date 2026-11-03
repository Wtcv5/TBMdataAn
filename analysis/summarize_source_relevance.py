"""Describe selected source states and response coverage without retuning choices."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'source_relevance_v1';BASE=OUT/'response_transfer_v1'


def main():
    raw=np.load(BASE/'dataset.npz');a=np.load(DEST/'selection.npz');cfg=json.loads((BASE/'data_config.json').read_text());rows=[]
    for name in ['full','relevant','random','shuffled']:
        ix=np.arange(len(raw['source_train_y'])) if name=='full' else a[name]
        delta=raw['source_train_y'][ix]*cfg['label_delta_std']+cfg['label_delta_mean'];x=raw['source_train_x'][ix]
        original=x[:,:,:6]*np.array(cfg['input_std'])+np.array(cfg['input_mean'])
        rows.append(dict(selection=name,n=len(ix),future_zero_labels=int((raw['source_train_truth'][ix]==0).sum()),
                         delta_mean=float(delta.mean()),delta_std=float(delta.std()),absolute_delta_q90=float(np.quantile(abs(delta),.9)),
                         history_change_mean=float(np.abs(original[:,-1]-original[:,0]).mean()),mean_relevance=float(a['relevance'][ix].mean())))
    pd.DataFrame(rows).to_csv(DEST/'selected_response_distribution.csv',index=False)
    s=pd.read_csv(DEST/'summary.csv');names=['full_source','relevant_source','random_source','shuffled_relevance'];labels=['Full5000','Related1000','Random1000','Permuted relevance1000']
    (DEST/'figures').mkdir(exist_ok=True);fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,stage in zip(axes,['source_only','target_adapted']):
        g=s[s.stage.eq(stage)&s.split.eq('evaluation')].set_index('model').loc[names]
        ax.bar(np.arange(4),g.MAE_mean,yerr=g.MAE_std,capsize=3,color=['#777777','#2a7d6b','#a0a0a0','#b89369']);ax.set_xticks(np.arange(4),labels,rotation=15,fontsize=8)
        ax.set_title(stage.replace('_',' ').capitalize());ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Target20s torque MAE; bars=optimizer-seed std');fig.tight_layout();fig.savefig(DEST/'figures/relevance_comparison.png',dpi=160);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
