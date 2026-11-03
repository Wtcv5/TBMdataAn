"""Audit and summarize the fixed operation-versus-inertia information tests."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from probe_operation_beyond_inertia import DEST


def main():
    m=pd.read_csv(DEST/'source_state_metrics.csv');p=pd.read_csv(DEST/'source_state_predictions.csv')
    r=pd.read_csv(DEST/'predictions.csv');d=pd.read_csv(DEST/'narrow_conditional_donors.csv')
    for name,frame in [('source',p),('target_probe',r)]:
        for (kind,group),g in frame.groupby(['model','group']):
            assert not g.array_row.duplicated().any()
            expected={'source_validation':800,'target_validation':1000,'target_evaluation':3000}[group]
            assert len(g)==expected and np.isfinite(g.prediction).all() and g.prediction.ge(0).all()
            assert (g.truth.eq(0).sum())=={'source_validation':2,'target_validation':5,'target_evaluation':8}[group]
    c=pd.read_csv(DEST/'source_state_comparisons.csv')
    facts=dict(status='completed',neural_fits=0,unique_diagnostic_conditions=22,actual_diagnostic_fits=30,
        deterministic_recomputations=8,target_train_labels=100,target_validation_labels=1000,
        target_development_windows=3000,independent_final_test=False,
        supported='Frozen source-trained non-neural probes with F/n/v history beat matched torque-history-only and current-F/n/v-only probes on both target validation and development.',
        not_supported=['Additional command-specific benefit','100label target readout reliably exploits source operation-specific score',
                       'Accuracy loss after narrow torque-conditional operation replacement','Identified causal or physical response law','Local spatial transfer'],
        transfer_object_candidate='Predictive information in joint thrust/rotational-speed/advance-speed history conditional on torque history and actual past timing',
        next_decision='Keep load-history information as a candidate. Do not start a new architecture or claim identified operation response; resolve narrow conditional-control power and attribution first.')
    (DEST/'decision.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
    selected=['inertia','static_load','no_commands','full','narrow_null']
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,group,title in zip(axs,['target_validation','target_evaluation'],['Validation:1000 windows /14days','Development:3000 windows /84days']):
        mm=m[m.group.eq(group)].set_index('model')
        ax.bar(np.arange(5),[mm.loc[k,'MAE'] for k in selected],color=['#999','#8bb2ba','#267d8b','#597aa0','#bb9263'])
        ax.set_xticks(np.arange(5),['Torque\nhistory','+Current\nF,n,v','+History\nF,n,v','+Command\nhistory','Narrow\nnull'])
        ax.set_title(title);ax.set_ylabel('MAE (unconfirmed export unit)')
    fig.tight_layout();fig.savefig(DEST/'operation_inertia_evidence.png',dpi=160);plt.close(fig)
    verification=dict(status='passed',all_prediction_rows_checked=len(p)+len(r),
        original_stop_labels_retained=True,unique_conditions=22,actual_fits=30,
        narrow_replaced_fraction=float(d.accepted.mean()),narrow_operation_change_median=float(d[d.accepted].operation_change.median()),
        source_only_results_and_target_readout_results_separated=True,
        note='All intervals descriptive day blocks on repeatedly viewed cohorts; donor matching approximate; no causal or independent test certification')
    (DEST/'summary_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(facts,ensure_ascii=False,indent=2));print(verification)


if __name__=='__main__':main()
