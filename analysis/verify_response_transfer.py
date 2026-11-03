"""Verify causal response data, label budget, saved networks and transfer contrasts."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from prepare_response_transfer import DEST, SOURCE, FIELDS
from train_response_transfer import ResponseModel, x_for, KINDS, SEEDS


def main():
    torch.set_num_threads(2);raw=dict(np.load(DEST/'dataset.npz'));cfg=json.loads((DEST/'data_config.json').read_text());protocol=json.loads((DEST/'training_protocol.json').read_text())
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((DEST.parent/path).read_bytes()).hexdigest()==digest
    for path,digest in protocol['input_hashes'].items():assert hashlib.sha256((DEST/path).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(DEST/'manifest.csv',parse_dates=['query_time','history_start','label_time']);lineage=pd.read_csv(DEST/'history_lineage.csv',parse_dates=['time']);perm=pd.read_csv(DEST/'command_permutations.csv')
    assert mf.groupby('group').size().to_dict()==dict(source_train=5000,source_validation=800,target_train=100,target_validation=1000,target_evaluation=3000)
    assert (mf.actual_horizon_seconds.between(20,25)).all();checked_observations=0
    for machine in ['TBM9','TBM10']:
        d=pd.read_parquet(SOURCE/f'{machine}_commands.parquet');subset=mf[mf.machine.eq(machine)]
        for group,g in subset.groupby('group'):
            ordered=g.sort_values('query_time');assert (ordered.history_start.iloc[1:].to_numpy()>ordered.label_time.iloc[:-1].to_numpy()).all()
            ix=np.array([np.arange(i-3,i+1) for i in g.query_row]);target=d.iloc[g.label_row.to_numpy()]
            assert d.command_candidate.to_numpy()[ix].all()
            assert np.all(d.source_id.to_numpy()[ix]==g.source_id.to_numpy()[:,None])
            t=d.time.to_numpy()[ix];assert ((np.diff(t,axis=1)/np.timedelta64(1,'s')>0)&(np.diff(t,axis=1)/np.timedelta64(1,'s')<=60)).all()
            assert np.array_equal(target.time.to_numpy(),g.label_time.to_numpy()) and target.core_valid.all()
            assert np.allclose(target['T'],raw[group+'_truth'])
            expected=(np.log1p(d[FIELDS].to_numpy()[ix])-np.array(cfg['input_mean']))/np.array(cfg['input_std'])
            assert np.allclose(expected,raw[group+'_x'][:,:,:6],atol=3e-6)
            rel=(t-g.query_time.to_numpy()[:,None])/np.timedelta64(1,'s')/60
            assert np.allclose(rel,raw[group+'_x'][:,:,6],atol=1e-6)
            assert np.allclose(np.log1p(d['T'].iloc[g.query_row]),raw[group+'_current_log_T'])
            delta=(np.log1p(target['T'].to_numpy())-raw[group+'_current_log_T']-cfg['label_delta_mean'])/cfg['label_delta_std']
            assert np.allclose(delta,raw[group+'_y'],atol=4e-6)
            l=lineage[lineage.group.eq(group)];assert len(l)==len(g)*4;checked_observations+=len(l)
        # Check core continuity between each query and label independently.
        t=d.time.to_numpy(dtype='datetime64[ns]');sid=d.source_id.to_numpy();v=d.core_valid.to_numpy();dt=np.diff(t)/np.timedelta64(1,'s')
        seg=np.cumsum(np.r_[True,(dt<=0)|(dt>60)|(sid[1:]!=sid[:-1])|~v[1:]|~v[:-1]])
        assert np.all(seg[subset.query_row]==seg[subset.label_row])
    targettrain=raw['target_train_x'][:,:,:6]*np.array(cfg['input_std'])+np.array(cfg['input_mean'])
    assert np.allclose(targettrain.reshape(-1,6).mean(0),cfg['input_mean'],atol=2e-5)
    for group in ['source_train','source_validation']:
        g=mf[mf.group.eq(group)].set_index('array_row');mapping=perm[perm.group.eq(group)].sort_values('array_row')
        assert sorted(mapping.donor_array_row)==list(range(len(g)))
        assert np.array_equal(g.loc[mapping.array_row].day.to_numpy(),g.loc[mapping.donor_array_row].day.to_numpy())
        assert np.allclose(raw[group+'_x'][mapping.donor_array_row.to_numpy(),:,4:6],raw[group+'_shuffled_commands'])
    assert mf[mf.group.eq('source_validation')].label_time.max()<mf[mf.group.eq('target_validation')].history_start.min()
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');stages=pd.read_csv(DEST/'stages.csv')
    assert stages.stage.eq('source_pretrain').sum()==15 and stages.stage.eq('target_fit').sum()==25
    assert stages[stages.stage.eq('target_fit')].train_labels.eq(100).all();metric_checks=0
    for kind in KINDS:
        mode='no_commands' if kind.endswith('no_commands') else 'full'
        for seed in SEEDS:
            model=ResponseModel();model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            assert sum(x.numel() for x in model.parameters())==3209
            for split in ['validation','evaluation']:
                group='target_'+split;x=x_for(raw,group,mode)
                with torch.no_grad():z=np.concatenate([model(x[j:j+512]).numpy() for j in range(0,len(x),512)])
                decoded=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))
                q=p[p.model.eq(kind)&p.seed.eq(seed)&p.split.eq(split)].sort_values('array_row')
                assert len(q)==len(x) and np.array_equal(q.array_row,np.arange(len(x)))
                assert np.allclose(decoded,q.prediction,rtol=1e-6,atol=1e-3) and np.allclose(q.truth,raw[group+'_truth'])
                e=q.prediction-q.truth;r=m[m.model.eq(kind)&m.seed.eq(seed)&m.split.eq(split)].iloc[0];baseline=np.abs(q.persistence-q.truth).mean()
                assert r.n==len(q) and np.isclose(e.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE) and np.isclose(100*(1-e.abs().mean()/baseline),r.skill_percent);metric_checks+=1
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        t=m[m.split.eq(r.split)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-t[r.model].mean()/t[r.reference].mean()),r.improvement_percent) and t[r.model].lt(t[r.reference]).sum()==r.winning_seeds
    # Paired daily-block uncertainty on mean per-seed absolute errors, not an ensemble.
    evaluations=p[p.split.eq('evaluation')].copy();evaluations['error']=(evaluations.prediction-evaluations.truth).abs()
    errors=evaluations.groupby(['array_row','model']).error.mean().unstack('model');days=mf[mf.group.eq('target_evaluation')].set_index('array_row').day
    daily=errors.join(days).groupby('day').agg({kind:['sum','count'] for kind in KINDS});rng=np.random.default_rng(20261102);draw=rng.integers(0,len(daily),size=(1000,len(daily)));intervals=[]
    for reference in ['target_only_full','transfer_no_commands','transfer_shuffled_commands']:
        a=daily[('transfer_full','sum')].to_numpy();b=daily[(reference,'sum')].to_numpy()
        gain=100*(1-a[draw].sum(1)/b[draw].sum(1))
        intervals.append(dict(reference=reference,resampling_unit='target query day',days=len(daily),draws=1000,lower_percent=float(np.quantile(gain,.025)),upper_percent=float(np.quantile(gain,.975))))
    pd.DataFrame(intervals).to_csv(DEST/'daily_block_intervals.csv',index=False)
    result=dict(status='passed',history_observations_reconciled=checked_observations,target_training_labels=100,nonoverlapping_observation_intervals=True,
                training_only_scaling=True,source_pretraining_before_target_validation=True,source_command_permutation_same_day=True,
                metric_rows_recomputed=metric_checks,all_target_checkpoints_replayed=True,input_hashes_unchanged=True,
                limitation='Temporal development replay; daily intervals do not establish independent-machine generalization')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result));print(pd.DataFrame(intervals).to_string(index=False))


if __name__=='__main__':main()
