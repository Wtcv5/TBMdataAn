"""Render CSV results in a separate process to avoid mixed OpenMP runtimes."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEST=Path(__file__).resolve().parent/'outputs/power_transport_v1'
summary=pd.read_csv(DEST/'summary.csv')
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
names=['plain_finetune','power_transport2','untied_F_T2','output_affine2','domain_zscore']
for ax,direction,title in zip(axs,['TBM10_to_TBM9','TBM9_to_TBM10'],['TBM10 to TBM9','TBM9 to TBM10']):
    s=summary[(summary.direction==direction)&summary.group.eq('target_evaluation')&summary.regime.eq('all')].set_index('kind')
    values=[s.loc[k,'MAE'] for k in names]
    ax.bar(['Fine-tune','Power2','Untied2','Output2','Zscore'],values,color=['#999','#287e89','#ba9361','#999','#999'])
    ax.set_title(title);ax.set_ylabel('DevelopmentMAE(exportunit)')
    for i,value in enumerate(values):ax.text(i,value+1,f'{value:.2f}',ha='center',fontsize=8)
    ax.set_ylim(0,max(values)*1.12)
fig.tight_layout();fig.savefig(DEST/'fixed_trial.png',dpi=160);plt.close(fig)
print('Rendered fixed_trial.png without importing torch.')
