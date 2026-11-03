"""Signed low-order load change versus unsigned historical deviation."""
import hashlib,json
import numpy as np
import pandas as pd
from probe_operation_order import DEST,transform,OPS
from probe_operation_beyond_inertia import BASE,GROUPS,estimator,decode


def features(x,mode):
    z=x.copy();z[:,:,4:6]=0
    for k in OPS:
        delta=x[:,:3,k].mean(1)-x[:,-1,k]
        if mode=='magnitude':delta=np.abs(delta)
        z[:,:3,k]=delta[:,None]
    assert np.array_equal(z[:,:,1],x[:,:,1]) and np.array_equal(z[:,:,6],x[:,:,6])
    assert np.array_equal(z[:,-1][:,OPS],x[:,-1][:,OPS])
    return z.reshape(len(x),-1)


def main():
    protocol=dict(question='Does the sign of current-versus-past-mean F/n/v deviation carry extra cross-tunnel predictive value?',
        trigger='Past3order not required, but past-mean/current encodings retain net trend; do not infer dynamics absent from order-null alone.',
        representations={'signed':'T history+past timing; currentF/n/v; signed past3mean minus currentF/n/v',
                         'magnitude':'Same, but only absolute magnitude of past3mean minus currentF/n/v',
                         'reference':'Existing past3mean plus currentF/n/v, exactly information-equivalent to signed encoding'},
        estimator='Identical source5000window80iteration7leaf absolute-error HistGB;100target-label scaling; no target fit or validation tuning',
        inference='Signed vs magnitude positive on validation/development can support low-order directional information in this probe, not physical causality. Signed and reference differ only in representation; finite-tree bias can affect performance.',
        caveat='Unsigned comparison also removes the side on which past operating levels lie. Any effect is not uniquely derivative or response-speed identification.',
        new_neural_fits=0)
    pp=DEST/'direction_protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    y=a['source_train_y']*cfg['label_delta_std']+cfg['label_delta_mean'];rows=[];predictions=[]
    for kind in ['signed','magnitude']:
        model=estimator();model.fit(features(a['source_train_x'],kind),y)
        for g in ['source_validation','target_validation','target_evaluation']:
            pred=decode(model.predict(features(a[g+'_x'],kind)),a[g+'_current_log_T']);truth=a[g+'_truth']
            gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            rows.append(dict(model=kind,group=g,MAE=float(abs(pred-truth).mean()),n=len(pred),zero_labels=int((truth==0).sum())))
            for i in range(len(pred)):predictions.append(dict(model=kind,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
    pr=pd.DataFrame(predictions);comparisons=[];rng=np.random.default_rng(42)
    for g,p in pr.groupby('group'):
        pivot=p.pivot(index=['array_row','day'],columns='model',values='prediction')
        truth=p.drop_duplicates('array_row').set_index(['array_row','day']).truth.reindex(pivot.index)
        e=pivot.sub(truth,axis=0).abs();agg=e.groupby(level='day').agg(['sum','count']);draws=[]
        for _ in range(1000):
            d=agg.iloc[rng.integers(0,len(agg),len(agg))]
            ce=d[('signed','sum')].sum()/d[('signed','count')].sum();re=d[('magnitude','sum')].sum()/d[('magnitude','count')].sum()
            draws.append(100*(1-ce/re))
        comparisons.append(dict(group=g,signed_MAE=float(e.signed.mean()),magnitude_MAE=float(e.magnitude.mean()),
            gain_percent=float(100*(1-e.signed.mean()/e.magnitude.mean())),days=len(agg),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975))))
    pd.DataFrame(rows).to_csv(DEST/'direction_metrics.csv',index=False);pr.to_csv(DEST/'direction_predictions.csv',index=False)
    pd.DataFrame(comparisons).to_csv(DEST/'direction_comparisons.csv',index=False)
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    for (kind,g),v in pr.groupby(['model','group']):
        assert len(v)=={'source_validation':800,'target_validation':1000,'target_evaluation':3000}[g]
        assert not v.array_row.duplicated().any() and v.truth.eq(0).sum()=={'source_validation':2,'target_validation':5,'target_evaluation':8}[g]
    (DEST/'direction_verification.json').write_text(json.dumps(dict(status='passed',new_source_fits=2,new_neural_fits=0,
        original_zero_labels_retained=True,protocol_hash=ph,predictions_checked=len(pr)),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))


if __name__=='__main__':main()
