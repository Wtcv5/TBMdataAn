"""Source-only randomized orientation control for low-order load deviations."""
import json,hashlib
import numpy as np
import pandas as pd
from probe_operation_direction import features,DEST,BASE,GROUPS
from probe_operation_beyond_inertia import estimator,decode
from probe_operation_order import OPS


def main():
    seeds=[301,302,303,304,305]
    protocol=dict(question='Does correctly aligned source orientation matter beyond the magnitude of past-mean/current F/n/v deviation?',
        trigger='Signed representation beats unsigned deviation on both target validation/development; test source-sign association rather than adding a network.',
        null='Shared random Rademacher multiplier per source window applied to all3signed F/n/v deviations, preserving exact magnitude, cross-channel relative orientation, currentF/n/v, torque history, timing and labels. Target inputs not randomized.',
        interpretation='Tests shared orientation association in engineered observable coordinates, not an admissible physical control intervention; relative cross-channel orientation remains.',
        frozen='Same5000source labels;28input columns;fixed80iteration7leaf absolute-error HistGB;100target-label scaling;no target fit or selection',
        seeds=seeds,new_neural_fits=0,independent_final_test=False)
    pp=DEST/'sign_null_protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    x=a['source_train_x'];y=a['source_train_y']*cfg['label_delta_std']+cfg['label_delta_mean'];original=features(x,'signed').reshape(x.shape)
    predictions=[];metrics=[];audits=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);sign=rng.choice([-1.,1.],size=len(x));z=original.copy()
        for k in OPS:z[:,:3,k]*=sign[:,None]
        assert np.array_equal(np.abs(z[:,:3][:,:,OPS]),np.abs(original[:,:3][:,:,OPS]))
        assert np.array_equal(z[:,-1],original[:,-1]) and np.array_equal(z[:,:,1],original[:,:,1]) and np.array_equal(z[:,:,6],original[:,:,6])
        audits.append(dict(seed=seed,reversed_fraction=float((sign<0).mean())))
        model=estimator();model.fit(z.reshape(len(x),-1),y)
        for g in ['source_validation','target_validation','target_evaluation']:
            pred=decode(model.predict(features(a[g+'_x'],'signed')),a[g+'_current_log_T']);truth=a[g+'_truth']
            gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            metrics.append(dict(model=f'sign_null_{seed}',group=g,MAE=float(abs(pred-truth).mean()),n=len(pred),zero_labels=int((truth==0).sum())))
            for i in range(len(pred)):predictions.append(dict(model=f'sign_null_{seed}',group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
    p=pd.DataFrame(predictions);aligned=pd.read_csv(DEST/'direction_predictions.csv');aligned=aligned[aligned.model.eq('signed')]
    comp=[];rng=np.random.default_rng(42)
    for (kind,g),v in p.groupby(['model','group']):
        ref=aligned[aligned.group.eq(g)].sort_values('array_row');v=v.sort_values('array_row')
        assert np.array_equal(ref.array_row,v.array_row) and np.allclose(ref.truth,v.truth)
        e=pd.DataFrame({'day':v.day.to_numpy(),'aligned':abs(ref.prediction.to_numpy()-v.truth.to_numpy()),'null':abs(v.prediction.to_numpy()-v.truth.to_numpy())})
        agg=e.groupby('day').agg(['sum','count']);draws=[]
        for _ in range(1000):
            b=agg.iloc[rng.integers(0,len(agg),len(agg))]
            ae=b[('aligned','sum')].sum()/b[('aligned','count')].sum();ne=b[('null','sum')].sum()/b[('null','count')].sum();draws.append(100*(1-ae/ne))
        comp.append(dict(model=kind,group=g,aligned_MAE=float(e.aligned.mean()),null_MAE=float(e['null'].mean()),
            gain_percent=float(100*(1-e.aligned.mean()/e['null'].mean())),days=len(agg),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975))))
    p.to_csv(DEST/'sign_null_predictions.csv',index=False);pd.DataFrame(metrics).to_csv(DEST/'sign_null_metrics.csv',index=False)
    pd.DataFrame(comp).to_csv(DEST/'sign_null_comparisons.csv',index=False);pd.DataFrame(audits).to_csv(DEST/'sign_null_audit.csv',index=False)
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    for (kind,g),v in p.groupby(['model','group']):
        assert len(v)=={'source_validation':800,'target_validation':1000,'target_evaluation':3000}[g] and not v.array_row.duplicated().any()
        assert v.truth.eq(0).sum()=={'source_validation':2,'target_validation':5,'target_evaluation':8}[g]
    (DEST/'sign_null_verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=0,new_source_diagnostic_fits=5,
        magnitudes_torque_timing_current_values_preserved=True,prediction_rows_checked=len(p),original_zero_labels_retained=True,protocol_hash=ph),indent=2),encoding='utf-8')
    print(pd.DataFrame(metrics).to_string(index=False));print(pd.DataFrame(comp).query('group != "source_validation"').to_string(index=False))


if __name__=='__main__':main()
