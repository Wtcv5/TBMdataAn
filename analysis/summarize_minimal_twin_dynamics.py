"""Summaries and figures without importing neural/OpenMP runtimes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEST=Path(__file__).resolve().parent/'outputs/minimal_twin_dynamics_v1'


def main():
    m=pd.read_csv(DEST/'metrics.csv');rows=[]
    for split,g in m.groupby('split'):
        p=g.pivot(index='seed',columns='model',values='MAE')
        for ref in ['source_no_update','output_two','unconstrained_damping_two','persistence','dynamic_two_wrong_section']:
            rows.append(dict(split=split,reference=ref,improvement_percent=100*(1-p.dynamic_two.mean()/p[ref].mean()),winning_seeds=int(p.dynamic_two.lt(p[ref]-1e-8).sum())))
    pd.DataFrame(rows).to_csv(DEST/'comparisons.csv',index=False)
    profiles=pd.read_csv(DEST/'training_damping_profiles.csv');plateau=[]
    for seed,g in profiles.groupby('seed'):
        losses=g[g.alpha_d.isin([-40.,-30.,-20.])].training_data_loss
        plateau.append(dict(seed=seed,damping_negative_plateau_loss_range=float(losses.max()-losses.min())))
    pd.DataFrame(plateau).to_csv(DEST/'damping_plateau.csv',index=False)
    s=pd.read_csv(DEST/'summary.csv');fig,axes=plt.subplots(1,2,figsize=(11,4))
    names=['persistence','source_no_update','dynamic_two','output_two','unconstrained_damping_two','dynamic_two_wrong_section']
    labels=['Persistence','Source','Dynamic2','Output2','Unconstrained2','Wrong-source2']
    g=s[s.split.eq('evaluation')].set_index('model').loc[names]
    axes[0].bar(np.arange(len(names)),g.MAE_mean,yerr=g.MAE_std,capsize=3,color=['#777','#aaa','#297d70','#6a9cbe','#c08a63','#b790b4']);axes[0].set_xticks(np.arange(len(names)),labels,rotation=20,fontsize=8)
    axes[0].set_ylabel('Raw torque MAE');axes[0].set_title('Development evaluation; seed std')
    for seed,g in profiles.groupby('seed'):axes[1].plot(g.alpha_d,g.training_data_loss,marker='o',label=str(seed))
    axes[1].set_xlabel('Damping offset, coupling fixed at unregularized fit');axes[1].set_ylabel('Training data loss');axes[1].set_title('Negative-offset plateau');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2)
    (DEST/'figures').mkdir(exist_ok=True);fig.tight_layout();fig.savefig(DEST/'figures/minimal_dynamics.png',dpi=160);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(plateau).to_string(index=False))


if __name__=='__main__':main()
