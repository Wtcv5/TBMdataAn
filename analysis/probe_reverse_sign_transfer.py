"""New reverse direction; freeze dates/budgets before reading outcome scores."""
import json,hashlib
import numpy as np
import pandas as pd
from prepare_response_transfer import eligible,thin,balanced,FIELDS
from pathlib import Path
from probe_operation_beyond_inertia import OUT,BASE,estimator,decode,view
from probe_operation_direction import features
from probe_operation_state_control import current_state
from probe_operation_order import OPS

DEST=OUT/'operation_reverse_v1'


def main():
    DEST.mkdir(exist_ok=True)
    vs=np.datetime64('2024-01-27T00:07:50');es=np.datetime64('2024-04-07T22:17:20');cut=np.datetime64('2024-01-06T00:00:00')
    protocol=dict(question='Does the candidate signed load-context information generalize to the reverse TBM9source toTBM10target direction?',
        boundary='New response-transfer direction, not a new tunnel/project or certified independent final test; raw data and previous baseline audit were examined.',
        frozen_dates=dict(source_train_label_before=str(cut),source_validation_label_before=str(vs),target_train_label_before=str(vs),target_validation_label_before=str(es),target_evaluation_query_after=str(es)),
        windows='Same4realobservations,20..25s torque label, originaleligible/interval-thinning/day-balancing rules, no future controls,retain stop labels',
        budgets=dict(source_train_max=5000,source_validation_max=800,target_train=100,target_validation_max=1000,target_evaluation_max=3000),
        scaling='100reverse-target training histories and labels only; target labels used for scaling, no target estimator fitted',
        models=['inertia','static_load','signed','magnitude','F_n_signed_v_magnitude']+[f'sign_null_{s}' for s in [301,302,303,304,305]],
        estimator='Identical fixed absolute-error HistGB,80iterations,7leaves,min10leaf,L2.1,lr.1,no earlystop or validation selection',
        criterion='Report signed vs magnitude, F+npartialvsallmagnitude, all5signnulls, and inertia/static/persistence. No best-subset selection or date adjustment based on results.',
        new_neural_fits=0,limitations='One twin pair, candidate physical units, observational relative-change information, not physical causality')
    pp=DEST/'protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    blocks={};records=[];input_hashes={}
    for machine in ['TBM9','TBM10']:
        path=OUT/'response_knowledge_v1'/f'{machine}_commands.parquet';input_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        d=pd.read_parquet(path);ix,future,phase=eligible(d,vs,es);t=d.time.to_numpy(dtype='datetime64[ns]');label=t[future[ix]]
        chosen={}
        if machine=='TBM9':
            for group,mask,budget,seed in [('source_train',label<cut,5000,20261111),
                       ('source_validation',(t[ix]>=cut)&(label<vs),800,20261112)]:
                chosen[group]=balanced(d,thin(d,ix[mask],future),budget,seed)
        else:
            for split,budget,seed in [('train',100,20261113),('validation',1000,20261114),('evaluation',3000,20261115)]:
                chosen['target_'+split]=balanced(d,thin(d,ix[phase[ix]==split],future),budget,seed)
        raw=d[FIELDS].to_numpy(float)
        for group,ids in chosen.items():
            x=np.zeros((len(ids),4,7),np.float32);truth=d['T'].iloc[future[ids]].to_numpy();cur=np.log1p(d['T'].iloc[ids].to_numpy())
            for j,k in enumerate(ids):
                hist=np.arange(k-3,k+1);x[j,:,:6]=np.log1p(raw[hist]);x[j,:,6]=(t[hist]-t[k])/np.timedelta64(1,'s')/60
                assert d.command_candidate.iloc[hist].all() and d.source_id.iloc[hist].nunique()==1
                records.append(dict(group=group,array_row=j,machine=machine,query_row=int(k),label_row=int(future[k]),
                    day=str(d.time.iloc[k].date()),history_start=str(d.time.iloc[k-3]),query_time=str(d.time.iloc[k]),label_time=str(d.time.iloc[future[k]]),
                    truth=float(truth[j]),current_T=float(np.expm1(cur[j])),actual_horizon_s=float((t[future[k]]-t[k])/np.timedelta64(1,'s'))))
            blocks[group+'_x']=x;blocks[group+'_truth']=truth;blocks[group+'_current_log_T']=cur
            blocks[group+'_y']=np.log1p(truth)-cur
    assert len(blocks['target_train_y'])==100 and len(blocks['source_train_y'])>=100
    tx=blocks['target_train_x'][:,:,:6].reshape(-1,6);mean=tx.mean(0);std=np.maximum(tx.std(0),.05)
    ym=float(blocks['target_train_y'].mean());ys=max(float(blocks['target_train_y'].std()),.05)
    for g in ['source_train','source_validation','target_train','target_validation','target_evaluation']:
        blocks[g+'_x'][:,:,:6]=(blocks[g+'_x'][:,:,:6]-mean)/std
    np.savez_compressed(DEST/'dataset.npz',**blocks)
    mf=pd.DataFrame(records);mf.to_csv(DEST/'manifest.csv',index=False)
    mf.groupby('group').agg(n=('array_row','size'),days=('day','nunique'),first=('history_start','min'),last=('label_time','max')).to_csv(DEST/'coverage.csv')
    (DEST/'data_config.json').write_text(json.dumps(dict(input_mean=mean.tolist(),input_std=std.tolist(),label_delta_mean=ym,label_delta_std=ys,input_hashes=input_hashes,
        group_counts={g:len(blocks[g+'_y']) for g in ['source_train','source_validation','target_train','target_validation','target_evaluation']},
        source_validation_note='No eligible source validation windows under fixed dates. Do not move dates; fixed estimators do not use source validation for selection.'),indent=2),encoding='utf-8')
    rows=[];predictions=[];seeds=[301,302,303,304,305]
    kinds=['inertia','static_load','signed','magnitude','F_n_signed_v_magnitude']+[f'sign_null_{s}' for s in seeds]
    for kind in kinds:
        def make(x):
            if kind=='inertia':return view(x,'inertia')
            if kind=='static_load':return current_state(x,False)
            if kind=='magnitude':return features(x,'magnitude')
            z=features(x,'signed').reshape(x.shape)
            if kind=='F_n_signed_v_magnitude':z[:,:3,3]=np.abs(z[:,:3,3])
            return z.reshape(len(x),-1)
        sx=make(blocks['source_train_x'])
        if kind.startswith('sign_null_'):
            z=sx.reshape(blocks['source_train_x'].shape).copy();rng=np.random.default_rng(int(kind.rsplit('_',1)[1]));sign=rng.choice([-1.,1.],size=len(z))
            for k in OPS:z[:,:3,k]*=sign[:,None]
            sx=z.reshape(len(z),-1)
        model=estimator();model.fit(sx,blocks['source_train_y'])
        for g in ['source_validation','target_validation','target_evaluation']:
            if not len(blocks[g+'_x']):continue
            x=blocks[g+'_x'];pred=decode(model.predict(make(x)),blocks[g+'_current_log_T']);truth=blocks[g+'_truth']
            gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            rows.append(dict(model=kind,group=g,n=len(pred),days=gm.day.nunique(),MAE=float(abs(pred-truth).mean()),zero_labels=int((truth==0).sum())))
            for i in range(len(pred)):predictions.append(dict(model=kind,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
        print('reverse condition',kind,flush=True)
    for g in ['target_validation','target_evaluation']:
        truth=blocks[g+'_truth'];pred=np.expm1(blocks[g+'_current_log_T']);gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
        rows.append(dict(model='persistence',group=g,n=len(pred),days=gm.day.nunique(),MAE=float(abs(pred-truth).mean()),zero_labels=int((truth==0).sum())))
        for i in range(len(pred)):predictions.append(dict(model='persistence',group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
    met=pd.DataFrame(rows);pr=pd.DataFrame(predictions);comp=[];rng=np.random.default_rng(42)
    for g,part in pr.groupby('group'):
        piv=part.pivot(index=['array_row','day'],columns='model',values='prediction');truth=part.drop_duplicates('array_row').set_index(['array_row','day']).truth.reindex(piv.index)
        err=piv.sub(truth,axis=0).abs()
        for candidate,ref in [('signed','magnitude'),('F_n_signed_v_magnitude','magnitude'),('signed','inertia'),('signed','static_load')]+[('signed',f'sign_null_{s}') for s in seeds]:
            agg=err[[candidate,ref]].groupby(level='day').agg(['sum','count']);draws=[]
            for _ in range(1000):
                b=agg.iloc[rng.integers(0,len(agg),len(agg))];ce=b[(candidate,'sum')].sum()/b[(candidate,'count')].sum();re=b[(ref,'sum')].sum()/b[(ref,'count')].sum();draws.append(100*(1-ce/re))
            comp.append(dict(group=g,candidate=candidate,reference=ref,candidate_MAE=float(err[candidate].mean()),reference_MAE=float(err[ref].mean()),
                gain_percent=float(100*(1-err[candidate].mean()/err[ref].mean())),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975))))
    met.to_csv(DEST/'metrics.csv',index=False);pr.to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(comp).to_csv(DEST/'comparisons.csv',index=False)
    assert pd.to_datetime(mf[mf.group.eq('source_train')].label_time).max()<pd.to_datetime(mf[mf.group.eq('target_validation')].history_start).min()
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in input_hashes.items())
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    for (kind,g),v in pr.groupby(['model','group']):
        truth=blocks[g+'_truth'];assert len(v)==len(truth) and not v.array_row.duplicated().any()
        assert np.isfinite(v.prediction).all() and v.prediction.ge(0).all() and v.truth.eq(0).sum()==int((truth==0).sum())
    (DEST/'verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=0,new_source_diagnostic_fits=10,prediction_rows_checked=len(pr),
        original_stop_labels_retained=True,source_labels_mature_before_target_validation=True,protocol_hash=ph,independent_final_test=False),indent=2),encoding='utf-8')
    print(met.to_string(index=False));print(pd.DataFrame(comp).query('group == "target_evaluation"').to_string(index=False),flush=True)


if __name__=='__main__':main()
