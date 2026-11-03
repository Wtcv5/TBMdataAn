"""Operating balance and candidate-section block uncertainty for fixed probes."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'local_response_value_v1';BASE=OUT/'twin_operator_transport_v1'


def main():
    a=np.load(DEST/'matching.npz');match=pd.read_csv(DEST/'matching_manifest.csv');mf=pd.read_csv(BASE/'query_manifest.csv',parse_dates=['query_time'])
    strict=match.status.eq('strict_overlap').to_numpy();counts=mf[strict].groupby('group').agg(windows=('array_row','size'),sections=('candidate_bin','nunique'),days=('query_time',lambda s:s.dt.date.nunique()))
    counts.to_csv(DEST/'strict_cohort_summary.csv')
    balance=[]
    for group in ['target_train','target_validation','target_evaluation']:
        rows=np.flatnonzero(strict&mf.group.eq(group).to_numpy());correct=[];wrong=[];query=[]
        for i in rows:
            mask=a['mask'][i];correct.extend(a['pool_operating'][a['correct'][i,mask]]);wrong.extend(a['pool_operating'][a['wrong'][i,mask]]);query.extend([a['query_operating'][i]]*int(mask.sum()))
        correct=np.asarray(correct);wrong=np.asarray(wrong);query=np.asarray(query)
        for j in range(correct.shape[1]):balance.append(dict(group=group,feature=j,correct_minus_wrong_source_std=float((correct[:,j]-wrong[:,j]).mean()/a['matching_scale'][j]),
            correct_minus_query_source_std=float((correct[:,j]-query[:,j]).mean()/a['matching_scale'][j]),wrong_minus_query_source_std=float((wrong[:,j]-query[:,j]).mean()/a['matching_scale'][j])))
    pd.DataFrame(balance).to_csv(DEST/'operating_balance.csv',index=False)
    p=pd.read_csv(DEST/'predictions.csv');p['error']=(p.prediction-p.truth).abs();intervals=[]
    for split,g in p.groupby('split'):
        e=g.groupby(['array_row','candidate_bin','model']).error.mean().unstack('model').reset_index().set_index('array_row')
        block=e.groupby('candidate_bin').sum(numeric_only=True);rng=np.random.default_rng(42);sample=rng.integers(0,len(block),(1000,len(block)))
        for ref in ['global_response','correct_static','matched_wrong_dynamic','correct_static_wrong_response','correct_permuted_response','global_matched_dynamic']:
            candidate=block.correct_dynamic.to_numpy();reference=block[ref].to_numpy();skill=100*(1-candidate[sample].sum(1)/reference[sample].sum(1))
            lo,hi=np.quantile(skill,[.025,.975])
            intervals.append(dict(split=split,reference=ref,section_blocks=len(block),skill_percent=100*(1-candidate.sum()/reference.sum()),lower_percent=lo if len(block)>=5 else np.nan,
                upper_percent=hi if len(block)>=5 else np.nan,interval_reported=len(block)>=5))
    pd.DataFrame(intervals).to_csv(DEST/'section_block_intervals.csv',index=False)
    s=pd.read_csv(DEST/'summary.csv');names=['global_response','correct_static','correct_dynamic','correct_permuted_response','correct_static_wrong_response','global_matched_dynamic'];labels=['Global','Local static','Local dynamic','Permuted response','Matched wrong response','Global matched']
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,split in zip(axes,['validation','evaluation']):
        q=s[s.split.eq(split)].set_index('model').loc[names];ax.bar(np.arange(len(names)),q.MAE_mean,yerr=q.MAE_std,capsize=3)
        ax.set_xticks(np.arange(len(names)),labels,rotation=22,fontsize=8);ax.set_title(split);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Raw torque MAE; fixed source-seed std');(DEST/'figures').mkdir(exist_ok=True);fig.tight_layout();fig.savefig(DEST/'figures/local_information_audit.png',dpi=160);plt.close(fig)
    print(counts.to_string());print(pd.DataFrame(intervals).to_string(index=False))


if __name__=='__main__':main()
