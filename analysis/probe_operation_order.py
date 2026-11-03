"""Does load-history benefit require chronology, or only historical states?"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from probe_operation_beyond_inertia import BASE,GROUPS,view,estimator,decode
from probe_operation_state_control import current_state

DEST=BASE.parent/'operation_order_v1'
SEEDS=[201,202,203,204,205]
OPS=[0,2,3]


def transform(x,mode,seed=0):
    z=x.copy();z[:,:,4:6]=0
    if mode=='static':return current_state(z,False).reshape(x.shape)
    if mode=='past_mean':
        for k in OPS:z[:,:3,k]=x[:,:3,k].mean(1)[:,None]
    elif mode=='joint_bag':
        # Canonical lexicographic ordering of the three past joint F/n/v tuples.
        # This preserves their multiset, current values, torque history and time,
        # while discarding the original chronological order.
        for i in range(len(x)):
            block=x[i,:3][:,OPS];order=np.lexsort((block[:,2],block[:,1],block[:,0]))
            for k in OPS:z[i,:3,k]=x[i,order,k]
    elif mode=='permuted':
        rng=np.random.default_rng(seed)
        for i in range(len(x)):
            order=rng.permutation(3)
            for k in OPS:z[i,:3,k]=x[i,order,k]
    assert np.array_equal(z[:,:,1],x[:,:,1])
    assert np.array_equal(z[:,:,6],x[:,:,6])
    assert np.array_equal(z[:,-1][:,OPS],x[:,-1][:,OPS])
    if mode in ['joint_bag','permuted']:
        for k in OPS:assert np.array_equal(np.sort(z[:,:3,k],axis=1),np.sort(x[:,:3,k],axis=1))
    return z


def main():
    DEST.mkdir(exist_ok=True)
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',Path(__file__)]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(question='Is beyond-inertia F/n/v-history information chronological response, or unordered past operating-state information?',
        trigger='Narrow donor torque matching made operation perturbations small; use within-window order controls without donor availability restriction.',
        primary='Chronological source F/n/v history versus canonical joint-bag history, holding all observed past F/n/v joint tuples, currentF/n/v, all torque history and all time intervals fixed.',
        secondary=['Past3F/n/v arithmetic means plus current values','Five source-only random permutations of past3jointF/n/v tuples',
                   'Five inference-only permutations with frozen chronological source predictor','CurrentF/n/v only','Pure torque history'],
        estimator='Same fixed source5000-window HistGB: absolute_error,80iterations,7leaves,min10leaf,L2.1; no target predictor fitting, earlystop or tuning.',
        budget='Existing100target-label scaling protocol; validation1000/development3000 originalwindows; no target labels fitted in this experiment; not zero-label transfer.',
        source_time='Source pretraining complete before target validation; offline source schedule not per-target-training-query online.',
        representations='Joint-bag is a deterministic unordered-set encoding used consistently at source fit and target prediction. It is not a physically reordered raw measurement.',
        permutation='Source training exchange past3F/n/v jointly, retaining true torque/times/currentF/n/v. Target inputs stay chronological. Inference-only control reported separately.',
        regime='All; rich_history if max normalized F/n/v past3 absolute adjacent-change RMS exceeds source-training75pct. Threshold uses inputs only, before new outcomes.',
        decision='Chronological knowledge requires chronological to beat joint-bag and source order-null controls on both validation/development or a prespecified meaningful regime. If bag adequate, focus on historical state context; if no perturbation power, inconclusive.',
        caveats=['Non-neural diagnostic, not new algorithm','Permutation is not a causal intervention and can alter T/load temporal consistency',
                 'Capacity limit equal but representation inductive bias differs','Repeatedly viewed development, no independent confirmation','Control settings excluded; no rock-property identification'],
        seeds=SEEDS,input_hashes=hashes,new_neural_fits=0)
    pp=DEST/'protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    x={g:a[g+'_x'] for g in GROUPS};y=a['source_train_y']*cfg['label_delta_std']+cfg['label_delta_mean']
    power={g:np.sqrt(np.mean(np.diff(x[g][:,:3][:,:,OPS],axis=1)**2,axis=2)).max(1) for g in GROUPS}
    threshold=float(np.quantile(power['source_train'],.75))
    # Perturbation-power audit is written before any new fitting or outcome scores.
    audit=[]
    for g in GROUPS:
        bag=transform(x[g],'joint_bag');perm=transform(x[g],'permuted',SEEDS[0])
        for mode,z in [('joint_bag',bag),('permuted',perm)]:
            change=np.sqrt(np.mean((z[:,:3][:,:,OPS]-x[g][:,:3][:,:,OPS])**2,axis=(1,2)))
            audit.append(dict(group=g,mode=mode,rows=len(z),changed_fraction=float((change>1e-8).mean()),
                median_change=float(np.median(change)),q95_change=float(np.quantile(change,.95)),rich_history_rows=int((power[g]>threshold).sum())))
    pd.DataFrame(audit).to_csv(DEST/'input_perturbation_audit.csv',index=False)
    pd.DataFrame([dict(rich_history_threshold=threshold,source_training_inputs_only=True)]).to_csv(DEST/'regime_config.csv',index=False)
    models={};predictions=[];metrics=[];fit_count=0
    variants=['chronological','inertia','static','past_mean','joint_bag']+[f'source_order_null_{s}' for s in SEEDS]
    for kind in variants:
        if kind=='inertia':tx=view(x['source_train'],'inertia')
        elif kind.startswith('source_order_null_'):tx=transform(x['source_train'],'permuted',int(kind.rsplit('_',1)[1])).reshape(len(y),-1)
        else:tx=transform(x['source_train'],kind).reshape(len(y),-1)
        model=estimator();model.fit(tx,y);models[kind]=model;fit_count+=1
        for g in ['source_validation','target_validation','target_evaluation']:
            if kind=='inertia':vx=view(x[g],'inertia')
            elif kind.startswith('source_order_null_'):vx=transform(x[g],'chronological').reshape(len(x[g]),-1)
            else:vx=transform(x[g],kind).reshape(len(x[g]),-1)
            pred=decode(model.predict(vx),a[g+'_current_log_T']);truth=a[g+'_truth']
            gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            for regime,mask in [('all',np.ones(len(pred),bool)),('rich_history',power[g]>threshold)]:
                ix=np.flatnonzero(mask);metrics.append(dict(model=kind,group=g,regime=regime,n=len(ix),days=int(gm.day.iloc[ix].nunique()),
                    MAE=float(abs(pred[ix]-truth[ix]).mean()),zero_labels=int((truth[ix]==0).sum())))
            for i in range(len(pred)):predictions.append(dict(model=kind,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i]),rich_history=bool(power[g][i]>threshold)))
        print('source condition',kind,flush=True)
    for seed in SEEDS:
        kind=f'inference_order_null_{seed}';model=models['chronological']
        for g in ['source_validation','target_validation','target_evaluation']:
            vx=transform(x[g],'permuted',seed).reshape(len(x[g]),-1)
            pred=decode(model.predict(vx),a[g+'_current_log_T']);truth=a[g+'_truth']
            gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            for regime,mask in [('all',np.ones(len(pred),bool)),('rich_history',power[g]>threshold)]:
                ix=np.flatnonzero(mask);metrics.append(dict(model=kind,group=g,regime=regime,n=len(ix),days=int(gm.day.iloc[ix].nunique()),MAE=float(abs(pred[ix]-truth[ix]).mean()),zero_labels=int((truth[ix]==0).sum())))
            for i in range(len(pred)):predictions.append(dict(model=kind,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i]),rich_history=bool(power[g][i]>threshold)))
    met=pd.DataFrame(metrics);pr=pd.DataFrame(predictions)
    old=pd.read_csv(BASE.parent/'operation_inertia_v1/source_state_metrics.csv')
    for new,prior in [('chronological','no_commands'),('inertia','inertia'),('static','static_load')]:
        left=met[(met.model==new)&(met.regime=='all')].sort_values('group').MAE.to_numpy()
        right=old[old.model==prior].sort_values('group').MAE.to_numpy()
        assert np.allclose(left,right,atol=1e-10,rtol=1e-12)
    comparisons=[];rng=np.random.default_rng(42)
    refs=['inertia','static','past_mean','joint_bag']+[f'source_order_null_{s}' for s in SEEDS]+[f'inference_order_null_{s}' for s in SEEDS]
    for g,part in pr.groupby('group'):
        for regime in ['all','rich_history']:
            ppred=part if regime=='all' else part[part.rich_history]
            piv=ppred.pivot(index=['array_row','day'],columns='model',values='prediction')
            truth=ppred.drop_duplicates('array_row').set_index(['array_row','day']).truth.reindex(piv.index)
            error=piv.sub(truth,axis=0).abs();agg=error.groupby(level='day').agg(['sum','count'])
            for ref in refs:
                draws=[]
                for _ in range(1000):
                    b=agg.iloc[rng.integers(0,len(agg),len(agg))]
                    ce=b[('chronological','sum')].sum()/b[('chronological','count')].sum();re=b[(ref,'sum')].sum()/b[(ref,'count')].sum()
                    draws.append(100*(1-ce/re))
                comparisons.append(dict(group=g,regime=regime,reference=ref,n=len(error),days=len(agg),
                    chronological_MAE=float(error.chronological.mean()),reference_MAE=float(error[ref].mean()),
                    gain_percent=float(100*(1-error.chronological.mean()/error[ref].mean())),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975))))
    met.to_csv(DEST/'metrics.csv',index=False);pr.to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    for (model,g),v in pr.groupby(['model','group']):
        assert len(v)=={'source_validation':800,'target_validation':1000,'target_evaluation':3000}[g]
        assert not v.array_row.duplicated().any() and np.isfinite(v.prediction).all() and v.prediction.ge(0).all()
        assert v.truth.eq(0).sum()=={'source_validation':2,'target_validation':5,'target_evaluation':8}[g]
    result=dict(status='passed',new_neural_fits=0,actual_source_diagnostic_fits=fit_count,
        new_source_conditions=7,deterministic_recomputations=3,inference_only_permutations=5,
        all_prediction_rows_checked=len(pr),prior_metrics_reproduced=9,
        same_current_values_torque_timing=True,original_zero_labels_retained=True,input_hashes_unchanged=True,protocol_hash=ph)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(met[(met.regime=='all')&(met.group=='target_evaluation')].to_string(index=False));print(result,flush=True)


if __name__=='__main__':main()
