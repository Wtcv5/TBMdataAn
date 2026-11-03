"""Paired error/drift summaries and uniform-MAE-run checkpoint replay."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector
from train_direction_tangent import DEST as FIRST,BASE,ResponseModel,representation,predict,SEEDS
from train_direction_tangent_mae import DEST as SECOND
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    torch.set_num_threads(2);a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    summaries=[];comparisons=[];rng=np.random.default_rng(42);verified=0;paths=set()
    for label,folder in [('Huber_selected',FIRST),('MAE_selected',SECOND)]:
        met=pd.read_csv(folder/'metrics.csv');pr=pd.read_csv(folder/'predictions.csv');stages=pd.read_csv(folder/'stages.csv')
        summ=met.groupby(['model','group']).agg(MAE=('MAE','mean'),MAE_std=('MAE','std')).reset_index();summ['selection']=label;summaries.extend(summ.to_dict('records'))
        for group,g in pr.groupby('group'):
            g=g.copy();g['absolute_error']=abs(g.prediction-g.truth)
            # Average errors across seeds, not predictions; no ensemble metric.
            avg=g.groupby(['model','array_row','day']).absolute_error.mean().reset_index()
            err=avg.pivot(index=['array_row','day'],columns='model',values='absolute_error');agg=err.groupby(level='day').agg(['sum','count'])
            for ref in ['finetune','random_project','inertia_project','output_project','source_frozen','target_only']:
                draws=[]
                for _ in range(1000):
                    d=agg.iloc[rng.integers(0,len(agg),len(agg))]
                    ce=d[('direction_project','sum')].sum()/d[('direction_project','count')].sum();re=d[(ref,'sum')].sum()/d[(ref,'count')].sum();draws.append(100*(1-ce/re))
                pivot=met[met.group.eq(group)].pivot(index='seed',columns='model',values='MAE')
                comparisons.append(dict(selection=label,group=group,reference=ref,
                    direction_MAE=float(err.direction_project.mean()),reference_MAE=float(err[ref].mean()),
                    gain_percent=float(100*(1-err.direction_project.mean()/err[ref].mean())),
                    low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),
                    winning_seeds=int((pivot.direction_project<pivot[ref]).sum()),n=len(err),days=len(agg)))
        if folder==SECOND:
            for seed in SEEDS:
                prot=torch.load(FIRST/'bases'/f'protection_{seed}.pt',weights_only=True)
                for kind in met[met.seed.eq(seed)].model.unique():
                    path=FIRST/'models'/f'source_{seed}.pt' if kind=='source_frozen' else SECOND/'models'/f'{kind}_{seed}.pt';paths.add(str(path))
                    model=ResponseModel();model.load_state_dict(torch.load(path,weights_only=True)['state_dict']);assert sum(p.numel() for p in model.parameters())==3209
                    if kind.endswith('_project'):
                        q=prot['bases'][kind.removesuffix('_project')];delta=parameters_to_vector(model.parameters()).detach()-prot['anchor'];assert (q@delta).norm()<5e-6
                    for group in ['target_validation','target_evaluation']:
                        x=torch.tensor(representation(a[group+'_x']),dtype=torch.float32);z=predict(model,x).numpy();ld=z*cfg['label_delta_std']+cfg['label_delta_mean']
                        pred=np.maximum(0,np.expm1(np.clip(a[group+'_current_log_T']+ld,-20,20)));truth=a[group+'_truth']
                        row=met[(met.seed==seed)&(met.model==kind)&met.group.eq(group)].iloc[0]
                        assert np.isclose(abs(pred-truth).mean(),row.MAE,rtol=1e-10,atol=1e-8);assert row.zero_labels==int((truth==0).sum());verified+=1
                    if kind!='source_frozen':
                        st=stages[(stages.seed==seed)&stages.model.eq(kind)].iloc[0]
                        val=met[(met.seed==seed)&met.model.eq(kind)&met.group.eq('target_validation')].MAE.iloc[0]
                        assert val<=st.initial_validation_MAE+1e-7
    summary=pd.DataFrame(summaries);comp=pd.DataFrame(comparisons)
    summary.to_csv(FIRST/'selection_sensitivity_summary.csv',index=False);comp.to_csv(FIRST/'comparisons.csv',index=False)
    dr=pd.read_csv(FIRST/'response_drift.csv');dr=dr[dr.group.eq('target_evaluation')].groupby('model').actual_contrast_MAE_log.mean()
    drift_reduction=float(100*(1-dr.direction_project/dr.finetune))
    decision=dict(status='mechanism_test_completed',new_neural_fits=65,source_fits=5,target_fits=60,
        reused_source_checkpoints_second_phase=5,parameters=3209,new_trainable_mechanism_parameters=0,
        primary_development_gain_percent=float(comp[(comp.selection=='Huber_selected')&comp.group.eq('target_evaluation')&comp.reference.eq('finetune')].gain_percent.iloc[0]),
        uniform_MAE_development_gain_percent=float(comp[(comp.selection=='MAE_selected')&comp.group.eq('target_evaluation')&comp.reference.eq('finetune')].gain_percent.iloc[0]),
        actual_direction_drift_reduction_percent=drift_reduction,
        conclusion='Selective response protection works numerically and preserves actual source direction contrast, but does not establish useful prediction advantage over plain/random/inertia/output controls. Retain direction-information evidence; do not finalize this protection mechanism.',
        novelty='Gradient projection established in OGD2020; application-specific protected response alone not proven independent contribution',
        independent_final_test=False,physical_causality=False,
        limitations='Fixed tangent,notexact nonlinear preservation;samepair/vieweddevelopment;selector sensitivity follows observation of original results')
    (FIRST/'decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    (SECOND/'verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=30,reused_source_checkpoints=5,
        checkpoints_checked=len(paths),metrics_replayed=verified,projection_constraints_checked=20,all3209parameters=True,
        validation_MAE_no_worse_than_epoch0=True,original_zero_labels_retained=True),indent=2),encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    names=['finetune','direction_project','random_project','inertia_project','output_project']
    labels=['Fine-tune','Direction','Random','Inertia','Output']
    for ax,sel,title in zip(axs,['Huber_selected','MAE_selected'],['Original Huber selection','Uniform validation-MAE selection']):
        s=summary[(summary.selection==sel)&summary.group.eq('target_evaluation')].set_index('model')
        vals=[s.loc[k,'MAE'] for k in names];ax.bar(labels,vals,color=['#999','#287e89','#999','#8a9caa','#999']);ax.set_title(title);ax.set_ylabel('Development MAE')
        for i,v in enumerate(vals):ax.text(i,v+.2,f'{v:.2f}',ha='center',fontsize=8)
        ax.set_ylim(240,258)
    fig.tight_layout();fig.savefig(FIRST/'direction_protection_comparison.png',dpi=160);plt.close(fig)
    print(comp.to_string(index=False));print(json.dumps(decision,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
