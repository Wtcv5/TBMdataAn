"""Aggregate channel attribution, robustness and the frozen reverse check."""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from probe_operation_sign_factorial import DEST as FORWARD
from probe_reverse_sign_transfer import DEST as REVERSE


def main():
    forward=pd.read_csv(FORWARD/'metrics.csv');reverse=pd.read_csv(REVERSE/'metrics.csv')
    rows=[]
    for direction,table in [('TBM10_to_TBM9',forward),('TBM9_to_TBM10',reverse)]:
        for group in ['target_validation','target_evaluation']:
            t=table[table.group.eq(group)]
            if direction=='TBM10_to_TBM9':
                t=t.set_index('mask');magnitude=t.loc[0,'MAE'];signed=t.loc[7,'MAE'];fn=t.loc[3,'MAE']
            else:
                t=t.set_index('model');magnitude=t.loc['magnitude','MAE'];signed=t.loc['signed','MAE'];fn=t.loc['F_n_signed_v_magnitude','MAE']
            rows.append(dict(direction=direction,group=group,magnitude_MAE=float(magnitude),signed_MAE=float(signed),
                F_n_signed_MAE=float(fn),signed_gain_percent=float(100*(1-signed/magnitude)),
                F_n_signed_gain_percent=float(100*(1-fn/magnitude))))
    summary=pd.DataFrame(rows);summary.to_csv(FORWARD/'bidirectional_summary.csv',index=False)
    month=pd.read_csv(FORWARD/'monthly_audit.csv');month=month[month.group.eq('target_evaluation')]
    loo=pd.read_csv(FORWARD/'leave_day_out.csv');contrib=pd.read_csv(FORWARD/'sign_contributions.csv')
    decision=dict(status='candidate_mechanism_evidence_frozen',
        candidate='Torque-inertia-conditioned relative F/n direction information for short-term torque prediction; retain currentv and magnitude context, no claim v irrelevant',
        bidirectional_signed_and_F_n_positive=bool((summary.signed_gain_percent>0).all() and (summary.F_n_signed_gain_percent>0).all()),
        direction_specific_scope='One twin pair, two transfer directions; not two independent projects',
        F_n_superadditive_coupling='not_supported_in_fixed_factorial_probe',
        source_orientation_null='All5forward and5reverse direction-randomization controls worse than aligned signed representation in validation/development',
        stop_effect='Future-zero labels slightly worsen in forward signed diagnostic; main benefit comes from positive-torque labels, all original zero labels retained',
        temporal_scope=dict(development_months=int(len(month)),improved_months=int(month.gain_percent.gt(0).sum()),
            leave_day_out_gain_min=float(loo[loo.group.eq('target_evaluation')].remaining_gain_percent.min())),
        algorithm_novelty_proven=False,physical_causality_proven=False,local5m_transfer_proven=False,
        new_neural_fits=0,completed_diagnostic_fits_this_turn=18,interrupted_then_repeated_fits=1,
        new_conditions=16,recomputed_prior_conditions=2,
        next_stage='A minimal transfer mechanism can now target this signed F/n response information; source/target inertia controls and response-direction randomization must remain. Do not add coupling or high-order temporal modules without evidence.',
        independent_final_test=False)
    (FORWARD/'mechanism_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.7))
    for ax,direction,title in zip(axs,['TBM10_to_TBM9','TBM9_to_TBM10'],['TBM10 to TBM9','TBM9 to TBM10']):
        s=summary[(summary.direction==direction)&summary.group.eq('target_evaluation')].iloc[0]
        vals=[s.magnitude_MAE,s.signed_MAE,s.F_n_signed_MAE]
        ax.bar(['Magnitude','All signs','F+n signs'],vals,color=['#aaa','#597f94','#237b83'])
        ax.set_title(title+' /3000development windows');ax.set_ylabel('MAE (unconfirmed export unit)')
        for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.2f}',ha='center',fontsize=9)
        ax.set_ylim(0,max(vals)*1.12)
    fig.tight_layout();fig.savefig(FORWARD/'bidirectional_sign_evidence.png',dpi=160);plt.close(fig)
    print(summary.to_string(index=False));print(json.dumps(decision,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
