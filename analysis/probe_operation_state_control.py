"""Follow-up disambiguation: current operating state versus response trajectory."""
import json,hashlib
import numpy as np
import pandas as pd
from probe_operation_beyond_inertia import BASE,DEST,GROUPS,view,estimator,decode


def current_state(x,commands):
    z=x.copy();channels=[0,2,3]+([4,5] if commands else [])
    for c in channels:z[:,:,c]=z[:,-1:,c]
    if not commands:z[:,:,4:6]=0
    return z.reshape(len(x),-1)


def nearest_torque_null(x,mf):
    hist=np.c_[x[:,:,1],np.diff(x[:,:,1],axis=1)];scale=np.maximum(hist.std(0),.05)
    frame=pd.DataFrame({'day':mf.day.to_numpy(),'timing':[tuple(r) for r in x[:,:,6]]})
    donor=np.arange(len(x));distance=np.full(len(x),np.nan)
    for _,g in frame.groupby(['day','timing']):
        ids=g.index.to_numpy()
        for i in ids:
            candidates=ids[ids!=i]
            if not len(candidates):continue
            d=np.sqrt(np.mean(((hist[candidates]-hist[i])/scale)**2,axis=1))
            j=int(np.argmin(d));donor[i]=candidates[j];distance[i]=d[j]
    caliper=float(np.nanquantile(distance,.75))
    accepted=np.isfinite(distance)&(distance<=caliper);donor[~accepted]=np.flatnonzero(~accepted)
    z=x.copy();z[:,:,[0,2,3,4,5]]=x[donor][:,:,[0,2,3,4,5]]
    assert np.array_equal(z[:,:,1],x[:,:,1]) and np.array_equal(z[:,:,6],x[:,:,6])
    assert np.array_equal(x[donor,:,6],x[:,:,6]) and np.array_equal(mf.day.to_numpy()[donor],mf.day.to_numpy())
    change=np.sqrt(np.mean((z[:,:,[0,2,3,4,5]]-x[:,:,[0,2,3,4,5]])**2,axis=(1,2)))
    return z,pd.DataFrame(dict(array_row=np.arange(len(x)),donor_row=donor,accepted=accepted,
        torque_distance=distance,operation_change=change)),caliper


def main():
    protocol=dict(purpose='Separate static current operating-condition information from historical operation/load trajectory information',
        trigger='Initial fixed probes show source-only full beats inertia, while target diagnostic readout fails. Broad torque-conditional replacements have high donor distance tail.',
        models=['Source torque history + current F,n,v,n_set,v_set repeated over past positions',
                'Source torque history + current F,n,v repeated, no commands',
                'Narrow source null: nearest within-day exact-timing torque donor; replace only distance <=source-nearest75pct'],
        frozen='Same5000source windows,100target scaling,28input columns,80iterations7leaves absolute-error HistGB. No target labels fitted or validation selection.',
        comparisons='Direct frozen source predictions against pure inertia, current-state controls, full histories, no-command histories,5broad nulls and narrow null. Report day blocks and original future zero labels.',
        inference='If current-state model equals or beats historical full response, do not claim temporal operation-response transfer; if nulls do not reduce accuracy, do not claim aligned operating information established.',
        status='Follow-up diagnostic, predeclared before these3fits; not an independent confirmation of the preceding experiment',new_neural_fits=0)
    path=DEST/'state_control_protocol.json';path.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(path.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    x={g:a[g+'_x'] for g in GROUPS};y=a['source_train_y']*cfg['label_delta_std']+cfg['label_delta_mean']
    sm=mf[mf.group.eq('source_train')].sort_values('array_row').reset_index(drop=True)
    null,donors,caliper=nearest_torque_null(x['source_train'],sm)
    donors.to_csv(DEST/'narrow_conditional_donors.csv',index=False)
    model_types=['inertia','full','no_commands','static_full','static_load','narrow_null']+[f'null_{s}' for s in [101,102,103,104,105]]
    # The original diagnostic source models are deterministic; recreate them
    # solely for per-window predictions and paired comparisons, not new search.
    from probe_operation_beyond_inertia import conditional_permutation
    predictions=[];metrics=[]
    for kind in model_types:
        tx=x['source_train'];mode=kind
        if kind=='narrow_null':tx=null;mode='full'
        if kind.startswith('null_'):tx,_,_=conditional_permutation(tx,sm,int(kind.split('_')[1]));mode='full'
        feat=lambda z:current_state(z,kind=='static_full') if kind.startswith('static_') else view(z,mode)
        model=estimator();model.fit(feat(tx),y)
        for g in ['source_validation','target_validation','target_evaluation']:
            p=decode(model.predict(feat(x[g])),a[g+'_current_log_T']);truth=a[g+'_truth']
            gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            metrics.append(dict(model=kind,group=g,MAE=float(abs(p-truth).mean()),n=len(p),days=int(gm.day.nunique()),zero_labels=int((truth==0).sum())))
            for i in range(len(p)):predictions.append(dict(model=kind,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(p[i])))
    pr=pd.DataFrame(predictions);met=pd.DataFrame(metrics)
    # Confirm exact reuse, before interpreting new3fits.
    old=pd.read_csv(DEST/'source_prior_metrics.csv');joint=old.merge(met,on=['model','group'],suffixes=('_old','_new'))
    assert np.allclose(joint.MAE_old,joint.MAE_new,rtol=1e-12,atol=1e-10)
    comp=[];rng=np.random.default_rng(42)
    for g,part in pr.groupby('group'):
        pi=part.pivot(index=['array_row','day'],columns='model',values='prediction')
        t=part.drop_duplicates('array_row').set_index(['array_row','day']).truth.reindex(pi.index)
        e=pi.sub(t,axis=0).abs()
        for candidate,reference in [('full','inertia'),('no_commands','inertia'),('full','static_full'),('no_commands','static_load'),
                                    ('full','no_commands'),('full','narrow_null')]+[('full',f'null_{s}') for s in [101,102,103,104,105]]:
            d=e[[candidate,reference]].groupby(level='day').agg(['sum','count']);samples=[]
            for _ in range(1000):
                b=d.iloc[rng.integers(0,len(d),len(d))]
                ce=b[(candidate,'sum')].sum()/b[(candidate,'count')].sum();re=b[(reference,'sum')].sum()/b[(reference,'count')].sum()
                samples.append(100*(1-ce/re))
            comp.append(dict(group=g,candidate=candidate,reference=reference,n=len(e),days=len(d),
                candidate_MAE=float(e[candidate].mean()),reference_MAE=float(e[reference].mean()),
                gain_percent=float(100*(1-e[candidate].mean()/e[reference].mean())),low=float(np.quantile(samples,.025)),high=float(np.quantile(samples,.975))))
    pr.to_csv(DEST/'source_state_predictions.csv',index=False);met.to_csv(DEST/'source_state_metrics.csv',index=False)
    pd.DataFrame(comp).to_csv(DEST/'source_state_comparisons.csv',index=False)
    (DEST/'state_control_verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=0,
        new_diagnostic_conditions=3,deterministic_source_model_recomputations=8,actual_diagnostic_fits=11,
        prior_metrics_reproduced=len(joint),narrow_null_replaced_fraction=float(donors.accepted.mean()),
        narrow_torque_caliper=caliper,narrow_changed_operations_mean=float(donors.operation_change.mean()),
        protocol_hash_unchanged=hashlib.sha256(path.read_bytes()).hexdigest()==ph,
        caveat='Conditional matching approximate; static/no-command controls are explanatory, not identified physical intervention'),indent=2),encoding='utf-8')
    print(met.to_string(index=False));print(pd.DataFrame(comp).query('group == "target_evaluation"').to_string(index=False),flush=True)


if __name__=='__main__':main()
