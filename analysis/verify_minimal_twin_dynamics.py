"""Replay learned minimal models and check causal inputs and fitted coefficients."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from minimal_twin_dynamics import MinimalTwinDynamics,archive_features
from train_minimal_twin_dynamics import predicted_delta,decode,SEEDS
from audit_minimal_identification import DEST,BASE,OUT


def main():
    torch.set_num_threads(2);a=dict(np.load(DEST/'source_dataset.npz'));t=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    for name in ['preparation.json','training_protocol.json']:
        for path,digest in json.loads((DEST/name).read_text())['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(BASE/'query_manifest.csv');original=pd.read_csv(OUT/'response_transfer_v1/manifest.csv',parse_dates=['history_start','label_time'])
    source_train=original[original.group.eq('source_train')].sort_values('array_row')
    lineage=pd.read_csv(DEST/'source_context_lineage.csv',parse_dates=['donor_label_time','query_history_start'])
    assert lineage.donor_label_time.lt(lineage.query_history_start).all()
    for (group,row),g in lineage.groupby(['group','array_row']):
        donors=g.donor_array_row.to_numpy();assert len(donors)<=16 and len(set(donors))==len(donors)
        expected_time=original[original.group.eq(group)].sort_values('array_row').history_start.iloc[row]
        assert g.query_history_start.eq(expected_time).all() and np.array_equal(g.donor_label_time.to_numpy(),source_train.label_time.iloc[donors].to_numpy())
        h=source_train.actual_horizon_seconds.iloc[donors].to_numpy()/60;r=a['source_train_delta'][donors]/h
        feat=np.r_[a['source_train_x'][donors,-1,:6].mean(0),r.mean(),r.std(),h.mean(),1]
        assert np.allclose(feat,a[group+'_features'][row],atol=1e-6)
    raw=t['archive_y']*cfg['label_delta_std']+cfg['label_delta_mean']
    af=archive_features(torch.tensor(t['archive_x']),torch.tensor(raw),torch.tensor(t['archive_horizon']),torch.tensor(t['archive_valid'])).numpy()
    assert np.allclose(a['target_features'],af[t['query_archive_index']])
    for r in pd.read_csv(DEST/'wrong_archive_manifest.csv').itertuples():
        assert r.wrong_bin!=r.target_bin and t['archive_maturity'][r.wrong_archive].max()<t['query_start'][r.array_row]
        valid=t['archive_valid'][r.wrong_archive].copy();valid[np.flatnonzero(valid)[r.pairs:]]=False
        assert valid.sum()==r.pairs==t['archive_valid'][r.source_archive].sum()
        f=archive_features(torch.tensor(t['archive_x'][r.wrong_archive:r.wrong_archive+1]),torch.tensor(raw[r.wrong_archive:r.wrong_archive+1]),torch.tensor(t['archive_horizon'][r.wrong_archive:r.wrong_archive+1]),torch.tensor(valid[None])).numpy()[0]
        assert np.allclose(f,a['target_wrong_features'][r.array_row])
    x=torch.tensor(t['query_x'],dtype=torch.float64);f=torch.tensor(a['target_features'],dtype=torch.float64);wrong=torch.tensor(a['target_wrong_features'],dtype=torch.float64)
    preds=pd.read_csv(DEST/'predictions.csv');metrics=pd.read_csv(DEST/'metrics.csv');selected=pd.read_csv(DEST/'selected_parameters.csv');fits=pd.read_csv(DEST/'parameter_fits.csv');checks=0
    assert len(metrics)==70 and len(fits)==60 and not preds.duplicated(['model','seed','split','array_row']).any()
    for seed in SEEDS:
        torch.manual_seed(seed);initial=MinimalTwinDynamics();model=MinimalTwinDynamics().double()
        model.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        assert sum(p.numel() for p in model.parameters())==521
        assert (model.source_operator.weight-initial.source_operator.weight.double()).abs().sum()>1e-5
        with torch.no_grad():base=model(x,f).numpy();wrong_delta=model(x,wrong).numpy()
        values=dict(source_no_update=base,wrong_section_no_update=wrong_delta,persistence=np.zeros(len(x)))
        for kind in ['dynamic_two','output_two','unconstrained_damping_two']:
            c=torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True);alpha=c['alpha'];assert alpha.numel()==2
            with torch.no_grad():values[kind]=predicted_delta(model,x,f,kind,alpha).numpy()
            r=selected[selected.model.eq(kind)&selected.seed.eq(seed)].iloc[0]
            assert np.allclose(alpha,[r.alpha_c,r.alpha_d])
            idx=np.flatnonzero(mf.group.eq('target_validation'));mae=abs(decode(values[kind][idx],t['query_current_log_T'][idx])-t['query_truth'][idx]).mean()
            initial_mae=abs(decode(base[idx],t['query_current_log_T'][idx])-t['query_truth'][idx]).mean()
            fit= fits[fits.model.eq(kind)&fits.seed.eq(seed)]
            assert np.isclose(mae,r.validation_mae) and np.isclose(mae,min(initial_mae,fit.validation_mae.min()))
            if kind=='dynamic_two':
                with torch.no_grad():values['dynamic_two_wrong_section']=model(x,wrong,alpha).numpy()
                op=model.matrix(f,alpha);assert torch.linalg.eigvalsh((op+op.transpose(1,2))/2).max()<1e-10
        for kind,d in values.items():
            for split,group in [('validation','target_validation'),('evaluation','target_evaluation')]:
                ix=np.flatnonzero(mf.group.eq(group));p=decode(d[ix],t['query_current_log_T'][ix]);truth=t['query_truth'][ix]
                g=preds[preds.model.eq(kind)&preds.seed.eq(seed)&preds.split.eq(split)].sort_values('array_row')
                assert np.array_equal(g.array_row,ix) and np.allclose(g.prediction,p,atol=1e-5) and np.allclose(g.truth,truth)
                e=p-truth;r=metrics[metrics.model.eq(kind)&metrics.seed.eq(seed)&metrics.split.eq(split)].iloc[0]
                persistence=np.expm1(t['query_current_log_T'][ix]);assert r.n==len(ix)
                assert np.isclose(r.MAE,abs(e).mean()) and np.isclose(r.RMSE,np.sqrt((e*e).mean())) and np.isclose(r.skill_percent,100*(1-abs(e).mean()/abs(persistence-truth).mean()));checks+=1
        # Independent finite-difference validation of training Jacobians.
        jac=pd.read_csv(DEST/'training_jacobians.csv');tr=np.flatnonzero(mf.group.eq('target_train'))
        for point in ['zero','fitted']:
            c=torch.load(DEST/'models'/f'dynamic_two_{seed}.pt',weights_only=True);alpha=c['alpha'] if point=='fitted' else torch.zeros(2,dtype=torch.float64)
            jj=[]
            with torch.no_grad():
                for k in range(2):
                    step=torch.zeros(2,dtype=torch.float64);step[k]=1e-4
                    jj.append(((model(x[tr],f[tr],alpha+step)-model(x[tr],f[tr],alpha-step))/(2e-4*cfg['label_delta_std'])).numpy())
            old=jac[jac.seed.eq(seed)&jac.point.eq(point)].sort_values('array_row')
            assert np.allclose(np.stack(jj,axis=1),old[['d_delta_d_coupling','d_delta_d_damping']].to_numpy(),rtol=2e-3,atol=1e-7)
        with torch.no_grad():assert torch.equal(model(x[:2],f[:2],horizon_seconds=0),torch.zeros(2,dtype=torch.float64))
    # Reconcile unregularized diagnostic losses independently of the optimizer.
    profiles=pd.read_csv(DEST/'training_damping_profiles.csv');deletions=pd.read_csv(DEST/'unregularized_section_deletions.csv')
    train=np.flatnonzero(mf.group.eq('target_train'));target_delta=torch.tensor(np.log1p(t['query_truth'][train])-t['query_current_log_T'][train],dtype=torch.float64)
    from torch.nn import functional as F
    for seed in SEEDS:
        model=MinimalTwinDynamics().double();model.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        with torch.no_grad():
            for r in profiles[profiles.seed.eq(seed)].itertuples():
                loss=F.smooth_l1_loss(model(x[train],f[train],torch.tensor([r.alpha_c_fixed,r.alpha_d]))/cfg['label_delta_std'],target_delta/cfg['label_delta_std'])
                assert np.isclose(float(loss),r.training_data_loss)
            for r in deletions[deletions.seed.eq(seed)].itertuples():
                keep=np.ones(len(train),bool)
                if r.omitted_section=='stop_zero_windows':keep=t['query_truth'][train]!=0
                elif r.omitted_section!='none':keep=mf.iloc[train].candidate_bin.to_numpy()!=int(r.omitted_section)
                assert keep.sum()==r.n
                loss=F.smooth_l1_loss(model(x[train[keep]],f[train[keep]],torch.tensor([r.alpha_c,r.alpha_d]))/cfg['label_delta_std'],target_delta[keep]/cfg['label_delta_std'])
                assert np.isclose(float(loss),r.objective)
    result=dict(status='passed',source_checkpoints_replayed=5,target_two_parameter_checkpoints=15,metric_rows_recomputed=checks,
        causal_source_context_links=len(lineage),correct_and_wrong_archives_budget_matched=True,validation_only_selection=True,
        source_operator_received_training_updates=True,analytic_jacobians_match_finite_differences=True,zero_horizon_identity=True,
        constrained_linear_symmetric_part_negative=True,input_hashes_unchanged=True,training_profiles_recomputed=len(profiles),unregularized_deletion_objectives_recomputed=len(deletions),
        caveat='Numerical Jacobian rank and spectral constraint do not establish structural identifiability, physical stability or forecast improvement.')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
