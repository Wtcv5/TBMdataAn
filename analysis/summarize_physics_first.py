"""Generate decision artifacts from the fixed physics-first diagnostics."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_physical_response import OUT,DEST,load


def main():
    a=dict(np.load(DEST/'physical_inputs.npz'));fit=a['source_fit']
    train=np.c_[a['source_physical'][fit],a['source_history'][fit,3]]
    lo=np.quantile(train,.005,axis=0);hi=np.quantile(train,.995,axis=0)
    audit=pd.read_csv(OUT/'file_audit.csv');rows=[]
    for machine in ['TBM9','TBM10']:
        d=load(machine);x=np.log1p(d[['F','p_raw','n_raw','v_raw']].clip(lower=0).to_numpy())
        flagged=d.raw_ok & ((x<lo)|(x>hi)).any(1)
        d['training_range_flag']=flagged
        d['ratio_flag']=d.raw_ok & ~(d.p_raw*d.n_raw/d.v_raw).between(.9,1.1)
        for sid,g in d.groupby('source_id'):
            rows.append(dict(machine=machine,source_id=int(sid),file=audit.file.iloc[int(sid)],
                raw_candidates=int(g.raw_ok.sum()),training_range_flags=int(g.training_range_flag.sum()),
                closure_flags=int(g.ratio_flag.sum()),v_raw_max=float(g.v_raw.max()),p_raw_max=float(g.p_raw.max()),
                flags_are_fault_diagnoses=False))
    pd.DataFrame(rows).to_csv(DEST/'file_anomaly_candidates.csv',index=False)
    (DEST/'anomaly_rules.json').write_text(json.dumps(dict(features=['F','recorded p','raw n','raw v'],
        log_lower=lo.tolist(),log_upper=hi.tolist(),source_fit_rows=int(fit.sum()),
        note='Source-fitting .005/.995 range flags are distribution diagnostics, not sensor fault limits; no row or prediction label is deleted'),indent=2),encoding='utf-8')
    metrics=pd.read_csv(DEST/'response_probe_metrics.csv')
    match=pd.read_csv(DEST/'response_probe_matches.csv')
    coverage=pd.read_csv(DEST/'response_probe_coverage.csv')
    # Reconstruct all controls from archived residual provenance and verify budgets.
    counts=match.groupby(['task','array_row','control']).size().unstack()
    assert counts.nunique(axis=1).eq(1).all()
    assert match.maturity.lt(match.query_start).all()
    assert match[match.control.eq('correct')].source_bin.eq(match[match.control.eq('correct')].query_bin).all()
    wrong=match[match.control.eq('wrong')];assert wrong.source_bin.ne(wrong.query_bin).all()
    supported=coverage[coverage.status.eq('common_support')]
    assert supported[supported.task.eq('level')].group.value_counts().get('target_validation',0)==0
    # Section bootstrap: descriptive interval on an already viewed cohort.
    predictions=pd.read_csv(DEST/'response_probe_predictions.csv')
    sub=predictions[(predictions.task=='increment') & (predictions.group=='target_evaluation') & (predictions.regime=='common_support')]
    pivot=sub.pivot(index=['array_row','candidate_bin'],columns='model',values='prediction')
    truth=sub.drop_duplicates('array_row').set_index(['array_row','candidate_bin']).truth.reindex(pivot.index)
    error=pivot.sub(truth,axis=0).abs();rng=np.random.default_rng(42);bins=error.index.get_level_values('candidate_bin').unique()
    intervals=[]
    for ref in ['global_prior','wrong','global_matched','response_permuted']:
        draws=[]
        for _ in range(1000):
            sampled=rng.choice(bins,len(bins),replace=True)
            bs=pd.concat([error.xs(b,level='candidate_bin') for b in sampled])
            draws.append(100*(1-bs.correct.mean()/bs[ref].mean()))
        intervals.append(dict(reference=ref,low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),
            blocks=len(bins),windows=len(error),descriptive_only=True))
    pd.DataFrame(intervals).to_csv(DEST/'diagnostic_section_intervals.csv',index=False)
    decision=dict(status='decision_recorded',phase='D6 evidence gate; stages executed in sequence within current session, not ten elapsed days',
        local_physical_transfer='insufficient_support',local_neural_expansion='not_started',
        positive_clue='On predeclared common-support20s cohort13development windows4sections, correct source diagnostic230.82MAE vs248.46global',
        reasons=['Only5training9validation13developmentwindows; validation covers1section',
                 'Correct source does not beat global-matched control on validation',
                 'Low-variation subset does not improve over global response on development',
                 'Contemporaneous F,p,n response comparison lacks a common-support validation cohort',
                 'Units, synchronous acquisition, common chainage/geology not externally certified'],
        retained_engineering_method='Existing3209parameter global response GRU pretraining and target adaptation; historical100label protocol only',
        final_new_local_physics_network=None,neural_fits_this_phase=0,
        TUST_status='Not ready for a novel physical local-transfer claim. Existing predictive transfer and diagnostic clue support continued scoped investigation, not submission readiness.')
    (DEST/'D6_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams['font.family']='DejaVu Sans'
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    c=coverage[coverage.task.eq('increment')]
    groups=['target_train','target_validation','target_evaluation']
    total=np.array([int(c.group.eq(g).sum()) for g in groups]);ok=np.array([int((c.group.eq(g)&c.status.eq('common_support')).sum()) for g in groups])
    axs[0].bar(['Train','Validation','Development'],total,color='#ddd',label='Original paired cohort')
    axs[0].bar(['Train','Validation','Development'],ok,color='#287f8e',label='Common support')
    for i,(v,n) in enumerate(zip(ok,total)):axs[0].text(i,n+8,f'{v}/{n}',ha='center')
    axs[0].set_ylim(0,760);axs[0].legend(fontsize=8);axs[0].set_title('Coverage is the main limitation')
    ev=metrics[(metrics.group=='target_evaluation')&(metrics.regime=='common_support')].set_index('model')
    names=['global_prior','correct','wrong','global_matched'];vals=[ev.loc[n,'MAE'] for n in names]
    axs[1].bar(['Global','Correct','Wrong','Matched\nglobal'],vals,color=['#999','#287f8e','#bd7951','#999'])
    axs[1].axhline(ev.persistence_MAE.iloc[0],ls='--',color='black',label='Persistence')
    axs[1].set_ylabel('MAE (unconfirmed export unit)');axs[1].set_title('13 development windows / 4 sections')
    axs[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(DEST/'physics_evidence.png',dpi=160);plt.close(fig)
    print(json.dumps(decision,ensure_ascii=False,indent=2));print(pd.DataFrame(intervals).to_string(index=False))


if __name__=='__main__':main()
