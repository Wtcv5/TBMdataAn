"""Resource figures from audited counts only; no model fitting or selection."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

DEST=Path(__file__).resolve().parent/'outputs/data_capacity_v1'


def main():
    folder=DEST/'figures';folder.mkdir(exist_ok=True)
    w=pd.read_csv(DEST/'window_capacity.csv');w=w[w.horizon_seconds.eq(20)]
    machines=['TBM1','TBM2','TBM3','TBM4','TBM5','TBM6','TBM8','TBM9','TBM10']
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for offset,mode,label in [(-.25,'core4','F/T/n/v history'),(0,'commands6','F/T/n/v + setpoints'),(.25,'torque_only','Torque history (different task)')]:
        q=w[w['mode'].eq(mode)].set_index('machine').loc[machines]
        bars=ax.bar(np.arange(len(machines))+offset,q.nonoverlapping_windows,width=.25,label=label)
        ax.bar_label(bars,labels=[f'{x/1000:.1f}k' if x>=1000 else str(x) for x in q.nonoverlapping_windows],rotation=90,padding=3,fontsize=7)
    ax.set_xticks(np.arange(len(machines)),machines);ax.set_ylabel('Eligible non-overlapping windows');ax.set_title('20..25s data capacity by task (not independent-machine samples)')
    ax.set_ylim(0,w.nonoverlapping_windows.max()*1.25);ax.legend()
    fig.savefig(folder/'window_capacity_20s.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,4),layout='constrained')
    major=['TBM5','TBM6','TBM8','TBM9','TBM10']
    for i,m in enumerate(major):
        d=pd.read_parquet(DEST/f'{m}_capacity.parquet',columns=['time','valid_core','active'])
        days=np.sort(d.loc[d.valid_core&d.active,'time'].dt.normalize().unique())
        ax.scatter(days,np.full(len(days),i),marker='|',s=100,label=m)
    ax.set_yticks(np.arange(len(major)),major);ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.grid(axis='x',alpha=.25);ax.set_title('Days containing valid active records; gaps are not interpolated')
    fig.savefig(folder/'observed_active_days.png',dpi=170);plt.close(fig)
    print('Saved capacity and observed-active-day figures.')


if __name__=='__main__':main()
