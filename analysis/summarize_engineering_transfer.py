"""Create section-replay artifacts and absolute engineering error summaries."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DEST=Path(__file__).resolve().parent/'outputs/engineering_transfer_v1'


def main():
    p=pd.read_csv(DEST/'predictions.csv');replay=pd.read_csv(DEST/'section_load_replay.csv');selection=json.loads((DEST/'replay_model.json').read_text())
    results=[]
    for (kind,seed,split),g in p.groupby(['model','seed','split']):
        for target in ['F','T']:
            y=g[target+'_true'].to_numpy();yp=g[target+'_pred'].to_numpy();e=yp-y
            results.append(dict(model=kind,seed=seed,split=split,target=target,n=len(g),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),
                                R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),MAE_over_mean_truth_percent=float(100*abs(e).mean()/y.mean())))
    table=pd.DataFrame(results);table.to_csv(DEST/'absolute_error_metrics.csv',index=False)
    chosen=table[table.model.eq('twin_attention')&table.seed.eq(selection['seed'])];chosen.to_csv(DEST/'selected_model_metrics.csv',index=False)
    ev=replay[replay.split.eq('evaluation')].sort_values('query_time').copy();ev['T_absolute_error']=(ev.T_pred-ev.T_true).abs()
    ev.nlargest(5,'T_absolute_error').to_csv(DEST/'largest_torque_errors.csv',index=False)
    (DEST/'figures').mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for ax,target in zip(axes,['T','F']):
        x=np.arange(1,len(ev)+1)
        ax.plot(x,ev[target+'_true'],'o-',label='Observed section running mean',lw=1)
        ax.plot(x,ev[target+'_pred'],'s-',label=f'Twin model (validation-selected seed {selection["seed"]})',lw=1)
        ax.plot(x,ev[target+'_persistence'],':',label='Current-value persistence',alpha=.7)
        new=~ev.previously_evaluated_bin
        ax.scatter(x[new],ev.loc[new,target+'_true'],s=100,facecolors='none',edgecolors='black',label='Added query' if target=='T' else None)
        ax.set_ylabel(target+' (original export units)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=2);axes[-1].set_xlabel('Evaluation query in time order; unequal time gaps')
    fig.tight_layout();fig.savefig(DEST/'figures/section_replay.png',dpi=160);plt.close(fig)
    print(chosen.to_string(index=False))


if __name__=='__main__':main()
