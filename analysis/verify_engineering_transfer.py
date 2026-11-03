"""Reconcile expanded labels, all checkpoints and a truth-free inference example."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from audit_twin_value import new_model, features
from audit_spatial_task import load_target
from prepare_engineering_transfer import DEST, OUT
from train_engineering_transfer import KINDS, SEEDS
from predict_engineering_transfer import predict


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'data_config.json').read_text());protocol=json.loads((DEST/'training_protocol.json').read_text())
    for configuration in [cfg,protocol]:
        for path,digest in configuration['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    raw=dict(np.load(DEST/'dataset.npz'));mf=pd.read_csv(DEST/'query_manifest.csv',parse_dates=['query_time','source_maturity','label_maturity'])
    old=pd.read_csv(OUT/'paired_memory_v0/query_manifest.csv');oldraw=np.load(OUT/'paired_memory_v0/development_dataset.npz')
    assert mf.split.value_counts().to_dict()==dict(train=108,evaluation=37,validation=31)
    assert mf.source_maturity.le(mf.query_time).all()
    for split,bound in [('train',cfg['validation_start']),('validation',cfg['evaluation_start'])]:assert mf[mf.split.eq(split)].label_maturity.lt(pd.Timestamp(bound)).all()
    common=0
    for j,r in old.iterrows():
        i=mf.index[mf.bin_id.eq(r.bin_id)][0];assert mf.split.iloc[i]==r.split
        for key in raw:assert np.allclose(raw[key][i],oldraw[key][j],atol=2e-6)
        common+=1
    ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std']);d,_=load_target();times=d.time.to_numpy(dtype='datetime64[ns]');labels=0
    for i,r in mf.iterrows():
        lo=np.searchsorted(times,np.datetime64(r.query_time),'left');hi=np.searchsorted(times,np.datetime64(r.label_maturity),'left');g=d.iloc[lo:hi]
        g=g[g.running&g.position_candidate.ge(r.bin_id*5)&g.position_candidate.lt((r.bin_id+1)*5)]
        agg=g.groupby('position_candidate')[['F','T']].mean();assert len(agg)>=4 and g.time.min()==r.query_time
        assert np.allclose(agg.mean().to_numpy(),np.expm1(raw['y'][i]*ys+ym),rtol=2e-5,atol=.02);labels+=1
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv')
    assert len(runs)==15 and runs.parameters_with_gradient.sub(7145).abs().le(10).all()
    assert not p.duplicated(['model','seed','split','query_index']).any();checks=0
    for kind in KINDS:
        a=features(raw,kind,np.zeros(len(mf),dtype=int))
        for seed in SEEDS:
            model=new_model(kind);model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for split in ['validation','evaluation']:
                ix=np.flatnonzero(mf.split.eq(split));b={k:v[ix] for k,v in a.items()}
                with torch.no_grad():decoded=np.maximum(0,np.expm1(np.clip(model(b).numpy()*ys+ym,-20,20)))
                g=p[p.model.eq(kind)&p.seed.eq(seed)&p.split.eq(split)].set_index('query_index');assert set(g.index)==set(ix);g=g.loc[ix]
                assert np.allclose(decoded,g[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                for j,target in enumerate(['F','T']):
                    e=g[target+'_pred']-g[target+'_true'];r=m[m.model.eq(kind)&m.seed.eq(seed)&m.split.eq(split)&m.target.eq(target)].iloc[0];base=np.abs(raw['persistence'][ix,j]-g[target+'_true'].to_numpy()).mean()
                    assert len(g)==r.n and np.isclose(e.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE) and np.isclose(100*(1-e.abs().mean()/base),r.skill_percent);checks+=1
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        t=m[m.split.eq(r.split)&m.target.eq(r.target)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-t.twin_attention.mean()/t[r.reference].mean()),r.improvement_percent) and t.twin_attention.lt(t[r.reference]).sum()==r.winning_seeds
    for r in pd.read_csv(DEST/'evaluation_subgroups.csv').itertuples():
        g=p[p.model.eq(r.model)&p.seed.eq(r.seed)&p.split.eq('evaluation')&p.previously_evaluated_bin.eq(r.previously_evaluated_bin)]
        assert len(g)==r.n and np.isclose((g[r.target+'_pred']-g[r.target+'_true']).abs().mean(),r.MAE)
    selection=json.loads((DEST/'replay_model.json').read_text());best=m[m.model.eq('twin_attention')&m.split.eq('validation')&m.target.eq('T')].sort_values(['MAE','seed']).iloc[0]
    assert selection['seed']==int(best.seed)
    # First added evaluation query, selected by time/order, never by its error.
    i=mf.index[mf.split.eq('evaluation')&~mf.previously_evaluated_bin][0];r=mf.loc[i]
    h=raw['history'][i];h=h[h[:,-1]>0];src=raw['source'][i];observations=[];positions=[]
    for point in h:
        values=np.maximum(0,np.expm1(point[:4]*np.array(cfg['input_std'])+np.array(cfg['input_mean'])))
        observations.append(dict(time=str(r.query_time+pd.Timedelta(seconds=round(float(point[4])*300))),file_id='verified_cached_target_history',**dict(zip(['F','T','n','v'],map(float,values)))))
    for offset,point in enumerate(src):
        if point[-1]<=0:continue
        values=np.expm1(point[:4]*np.array(cfg['input_std'])+np.array(cfg['input_mean']))
        positions.append(dict(offset=offset,**dict(zip(['F','T','n','v'],map(float,values)))))
    request=dict(query_time=str(r.query_time),bin_id=int(r.bin_id),history=observations,
                 source_archive=dict(bin_id=int(r.bin_id),completed_at=str(r.source_maturity),positions=positions))
    (DEST/'example_request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
    answer=predict(request);expected=p[p.model.eq('twin_attention')&p.seed.eq(selection['seed'])&p.query_index.eq(i)].iloc[0]
    assert np.allclose([answer['F_mean'],answer['T_mean']],[expected.F_pred,expected.T_pred],rtol=1e-5,atol=.05)
    (DEST/'example_prediction.json').write_text(json.dumps(answer,indent=2),encoding='utf-8')
    bad=json.loads(json.dumps(request));bad['source_archive']['completed_at']=str(r.query_time+pd.Timedelta(seconds=1))
    try:predict(bad)
    except ValueError:pass
    else:raise AssertionError('Future source archive accepted')
    result=dict(status='passed',old_queries_unchanged=common,labels_reconstructed=labels,metrics_recomputed=checks,
                all_checkpoint_predictions_recomputed=True,split_purge_and_source_maturity_passed=True,
                subgroup_metrics_recomputed=True,validation_only_replay_seed=selection['seed'],
                truth_free_inference_example_matches=True,future_archive_rejected=True,input_hashes_unchanged=True)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
