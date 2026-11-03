"""Evidence decision for chronology versus low-order signed load context."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from probe_operation_order import DEST


def main():
    order=pd.read_csv(DEST/'metrics.csv');direction=pd.read_csv(DEST/'direction_metrics.csv')
    null=pd.read_csv(DEST/'sign_null_metrics.csv');comparisons=pd.read_csv(DEST/'sign_null_comparisons.csv')
    combined=[]
    for group in ['target_validation','target_evaluation']:
        o=order[(order.group==group)&(order.regime=='all')].set_index('model')
        d=direction[direction.group==group].set_index('model');n=null[null.group==group]
        for kind in ['inertia','static','chronological','past_mean','joint_bag']:
            combined.append(dict(group=group,model=kind,MAE=float(o.loc[kind,'MAE'])))
        for kind in ['signed','magnitude']:combined.append(dict(group=group,model=kind,MAE=float(d.loc[kind,'MAE'])))
        combined.append(dict(group=group,model='sign_null_mean',MAE=float(n.MAE.mean())))
    summary=pd.DataFrame(combined);summary.to_csv(DEST/'evidence_summary.csv',index=False)
    files=['verification.json','direction_verification.json','sign_null_verification.json']
    checks=[json.loads((DEST/p).read_text()) for p in files]
    assert all(c['status']=='passed' for c in checks)
    assert comparisons[comparisons.group.eq('target_validation')].gain_percent.gt(0).all()
    assert comparisons[comparisons.group.eq('target_evaluation')].gain_percent.gt(0).all()
    decision=dict(status='candidate_information_narrowed',chronological_past3_order='not_established_as_necessary',
        transferable_candidate='Signed deviation of past3mean log1p(F,n,v) from current values, conditional on torque history/current operating levels/real past time intervals',
        evidence='Signed vs magnitude improves validation/development2.64%/1.85%; aligned source orientations outperform5source sign-null controls on both target splits.',
        no_new_information_claim='Signed and pastmean+current encodings are invertible equivalents; their difference in finite-tree accuracy is representation bias, not additional measurements or automatic algorithm novelty.',
        scope='Global sourceTBM10 to targetTBM9 predictive association; not local5m transfer, causal intervention, rock parameter identification or independent confirmation',
        new_neural_fits=0,new_diagnostic_conditions=14,actual_diagnostic_fits=17,deterministic_recomputations=3,
        independent_final_test=False,new_algorithm_demonstrated=False,
        next_step='Keep one core candidate: inertia-conditioned signed load-context transfer. Validate this information with fixed controls/independent data before designing a minimal neural implementation; do not add high-order dynamics without evidence.')
    (DEST/'decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    names=['chronological','past_mean','joint_bag','magnitude','signed','sign_null_mean']
    labels=['Ordered','Past\nmean','Joint\nbag','Magnitude','Signed\nchange','Sign-null\nmean']
    for ax,g,title in zip(axs,['target_validation','target_evaluation'],['Validation:1000windows /14days','Development:3000windows /84days']):
        s=summary[summary.group.eq(g)].set_index('model')
        ax.bar(np.arange(6),[s.loc[k,'MAE'] for k in names],color=['#999','#999','#999','#b89468','#267d8b','#b85a56'])
        ax.set_xticks(np.arange(6),labels);ax.set_title(title);ax.set_ylabel('MAE (unconfirmed export unit)')
    fig.tight_layout();fig.savefig(DEST/'order_and_signed_context.png',dpi=160);plt.close(fig)
    print(summary.to_string(index=False));print(json.dumps(decision,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
