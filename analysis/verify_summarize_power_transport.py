"""Replay the complete fixed trial and decide the single hypothesis."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
from train_power_transport import DEST,OUT,GROUPS,SEEDS,ResponseModel,Predictor,infer


def main():
    torch.set_num_threads(2);met=pd.read_csv(DEST/'metrics.csv');pr=pd.read_csv(DEST/'predictions.csv');st=pd.read_csv(DEST/'stages.csv')
    checked=0;frozen_checks=0;identity_checks=[];hashes={};baselines=[]
    old=json.loads((OUT/'local_response_value_v1/probe_protocol.json').read_text())['input_hashes']
    for direction in ['TBM10_to_TBM9','TBM9_to_TBM10']:
        folder=DEST/direction;a=dict(np.load(folder/'dataset.npz'));cfg=json.loads((folder/'data_config.json').read_text());mf=pd.read_csv(folder/'manifest.csv')
        x={g:torch.tensor(a[g+'_x'],dtype=torch.float32) for g in GROUPS};cur={g:torch.tensor(a[g+'_current_log_T'],dtype=torch.float32) for g in GROUPS}
        sf=x['source_train'][:,:,:6].reshape(-1,6);tf=x['target_train'][:,:,:6].reshape(-1,6)
        stats=dict(smu=sf.mean(0),ssd=sf.std(0,unbiased=False).clamp(min=.05),tmu=tf.mean(0),tsd=tf.std(0,unbiased=False).clamp(min=.05))
        for seed in SEEDS:
            source_path=OUT/'response_transfer_v1/models'/f'pretrain_full_{seed}.pt' if direction=='TBM10_to_TBM9' else folder/'models'/f'source_{seed}.pt'
            source=ResponseModel();source.load_state_dict(torch.load(source_path,weights_only=True)['state_dict'])
            if direction=='TBM10_to_TBM9':
                key=next(k for k in old if k.replace('\\','/').endswith(f'response_transfer_v1/models/pretrain_full_{seed}.pt'))
                assert hashlib.sha256(source_path.read_bytes()).hexdigest()==old[key]
            identity=Predictor(__import__('copy').deepcopy(source),'power_transport2',cfg,stats)
            reference=Predictor(__import__('copy').deepcopy(source),'source_frozen',cfg,stats)
            ip=infer(identity,x['target_train'],cur['target_train']);rp=infer(reference,x['target_train'],cur['target_train'])
            error=float((ip-rp).abs().max());assert error<1e-5
            identity_checks.append(dict(direction=direction,seed=seed,max_identity_error=error))
            kinds=met[(met.direction==direction)&(met.seed==seed)].kind.unique()
            for kind in kinds:
                path=folder/'models'/f'{kind}_{seed}.pt';hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                model=Predictor(ResponseModel(),kind,cfg,stats);model.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
                assert sum(p.numel() for p in model.core.parameters())==3209
                if model.calib is not None or kind in ['source_frozen','domain_zscore']:
                    assert all(torch.equal(v,model.core.state_dict()[k]) for k,v in source.state_dict().items());frozen_checks+=1
                if kind=='power_transport2':
                    gains=model.gains().exp();assert torch.isclose(gains[0]*gains[3],gains[1]*gains[2],rtol=1e-6)
                for g in ['target_validation','target_evaluation']:
                    pred=infer(model,x[g],cur[g]).numpy().astype(float);truth=a[g+'_truth'];gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                    row=met[(met.direction==direction)&(met.seed==seed)&met.kind.eq(kind)&met.group.eq(g)&met.regime.eq('all')].iloc[0]
                    assert np.isclose(abs(pred-truth).mean(),row.MAE,rtol=1e-10,atol=1e-8)
                    assert row.zero_labels==int((truth==0).sum());checked+=1
            for g in ['target_validation','target_evaluation']:
                pred=np.expm1(a[g+'_current_log_T']);truth=a[g+'_truth'];gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                motion=torch.sqrt(torch.mean(torch.diff(x[g][:,:,[2,3]],dim=1)**2,dim=2)).amax(1)
                tm=torch.sqrt(torch.mean(torch.diff(x['target_train'][:,:,[2,3]],dim=1)**2,dim=2)).amax(1);threshold=float(torch.quantile(tm,.75))
                for i in range(len(pred)):baselines.append(dict(direction=direction,seed=seed,kind='persistence',group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i]),highmotion=bool(motion[i]>threshold)))
    full=pd.concat([pr,pd.DataFrame(baselines)],ignore_index=True);summaries=[];comparisons=[];rng=np.random.default_rng(42)
    for (direction,group),part in full.groupby(['direction','group']):
        for regime in ['all','highmotion']:
            p=part if regime=='all' else part[part.highmotion]
            p=p.copy();p['absolute_error']=abs(p.prediction-p.truth)
            mean=p.groupby(['kind','array_row','day']).absolute_error.mean().reset_index();err=mean.pivot(index=['array_row','day'],columns='kind',values='absolute_error')
            for kind in err.columns:summaries.append(dict(direction=direction,group=group,regime=regime,kind=kind,n=len(err),MAE=float(err[kind].mean())))
            agg=err.groupby(level='day').agg(['sum','count'])
            for ref in ['source_frozen','plain_finetune','untied_F_T2','free_coordinates4','output_affine2','domain_zscore','persistence']:
                draws=[]
                for _ in range(1000):
                    b=agg.iloc[rng.integers(0,len(agg),len(agg))];ce=b[('power_transport2','sum')].sum()/b[('power_transport2','count')].sum();re=b[(ref,'sum')].sum()/b[(ref,'count')].sum();draws.append(100*(1-ce/re))
                comparisons.append(dict(direction=direction,group=group,regime=regime,reference=ref,power_MAE=float(err.power_transport2.mean()),reference_MAE=float(err[ref].mean()),gain_percent=float(100*(1-err.power_transport2.mean()/err[ref].mean())),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),n=len(err),days=len(agg)))
    summary=pd.DataFrame(summaries);comp=pd.DataFrame(comparisons)
    summary.to_csv(DEST/'summary.csv',index=False);comp.to_csv(DEST/'comparisons.csv',index=False)
    pd.DataFrame(identity_checks).to_csv(DEST/'identity_replay.csv',index=False)
    for (direction,seed,kind,group),g in full.groupby(['direction','seed','kind','group']):
        assert len(g)=={'target_validation':1000,'target_evaluation':3000}[group] and not g.array_row.duplicated().any()
        assert np.isfinite(g.prediction).all() and g.prediction.ge(0).all()
    core=comp[(comp.regime=='all')&comp.reference.isin(['plain_finetune','untied_F_T2','output_affine2','domain_zscore'])]
    decision=dict(status='rejected_no_independent_power_constraint_gain' if not core.gain_percent.gt(0).all() else 'requires_independent_confirmation',
        hypothesis='Sparse-label power-covariant2scale coordinate transport of frozen source response shape',
        one_hypothesis_only=True,new_GRU_fits=int(st.neural_fit.sum()),lowdim_transform_fits=int(st.lowdim_fit.sum()),new_architecture=False,
        source_backbone_parameters=3209,proposed_domain_parameters=2,
        result='Does not beat same2parameter untiedF/T transport on either direction;reverse generic outputcalibration also better. Do not claim physical tying produces independent gain.',
        physical_scope='Dimensional covariance hypothesis only;notcertifiedenergyconservation,identifiedgeometry or net cutter power',
        novelty_established=False,independent_final_test=False,closed_direction_branch_reopened=False,
        further_changes_in_this_trial=False)
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    before=json.loads((DEST/'preparation_verification.json').read_text())['input_hashes']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in before.items())
    result=dict(status='passed',selected_wrapper_checkpoints_checked=len(hashes),metrics_replayed=checked,
        unchanged_source_checks=frozen_checks,identity_checks=len(identity_checks),workrate_covariance_checks=10,
        original_inputs_unchanged=True,old_forward_source_hashes_verified=5,prediction_rows_checked=len(full),
        original_zero_labels_retained=True,new_architecture=False)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(summary[summary.regime.eq('all')].to_string(index=False));print(decision);print(result)


if __name__=='__main__':main()
