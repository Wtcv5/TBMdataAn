"""Full2^3 sign-information ablation, with time/stop robustness accounting."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
from probe_operation_direction import features
from probe_operation_beyond_inertia import BASE,GROUPS,estimator,decode
from probe_operation_order import OPS

DEST=BASE.parent/'operation_factorial_v1'
NAMES=['F','n','v']


def subset_features(x,mask):
    z=features(x,'signed').reshape(x.shape)
    for j,k in enumerate(OPS):
        if not (mask & (1<<j)):z[:,:3,k]=np.abs(z[:,:3,k])
    assert np.array_equal(z[:,:,1],x[:,:,1]) and np.array_equal(z[:,:,6],x[:,:,6])
    assert np.array_equal(z[:,-1][:,OPS],x[:,-1][:,OPS])
    return z.reshape(len(x),-1)


def bootstrap_difference(frame,rng,relative=False):
    sums=frame.groupby('day')[['candidate','reference']].agg(['sum','count'])
    draws=[]
    for _ in range(1000):
        b=sums.iloc[rng.integers(0,len(sums),len(sums))]
        ce=b[('candidate','sum')].sum()/b[('candidate','count')].sum()
        re=b[('reference','sum')].sum()/b[('reference','count')].sum()
        draws.append(100*(1-ce/re) if relative else re-ce)
    return float(np.quantile(draws,.025)),float(np.quantile(draws,.975))


def main():
    DEST.mkdir(exist_ok=True)
    inputs=[BASE/'dataset.npz',BASE/'manifest.csv',BASE/'data_config.json',Path(__file__)]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    protocol=dict(question='Which of F,n,v sign-information channels contribute beyond magnitude/current states/torque inertia, and do benefits survive temporal/stop auditing?',
        design='All8subsets of signed F/n/v deviations. Every channel magnitude, currentF/n/v, fullT history and timing retained; absent sign replaced by absolute deviation, not channel deletion.',
        fixed='Same5000source labels,28features,80iteration7leaf absolute-error HistGB,min10leaf,L2.1,no target fit,tuning or subset selection',
        budget='Existing100target-training-label normalization;1000validation/3000development all original windows; not23label or zero-label',
        primary='Full signed vs full unsigned; factorial per-sign information contributions and complete8subset table; do not select a new best subset on development.',
        attribution='Exact3feature Shapley allocation of per-sample absolute-error reduction across8fixed source models; diagnostic, not physical force contribution or algorithmic transfer weights.',
        robustness='All calendar-month development summaries,day-block uncertainty and leave-one-day-out gains. Future-zero vs positive-label audit is retrospective accounting only, never prediction-time gating or label deletion.',
        limitations=['Signs correlated and some sign subsets may be ambiguous physical states','Finite-tree representation bias persists','Shapley interactions are predictor ablation effects, not physical coupling identification','Viewed development, not independent confirmation'],
        input_hashes=hashes,new_neural_fits=0)
    pp=DEST/'protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    y=a['source_train_y']*cfg['label_delta_std']+cfg['label_delta_mean'];predictions=[];metrics=[]
    for mask in range(8):
        model=estimator();model.fit(subset_features(a['source_train_x'],mask),y)
        for group in ['source_validation','target_validation','target_evaluation']:
            pred=decode(model.predict(subset_features(a[group+'_x'],mask)),a[group+'_current_log_T']);truth=a[group+'_truth']
            gm=mf[mf.group.eq(group)].sort_values('array_row').reset_index(drop=True)
            label='+'.join(NAMES[j] for j in range(3) if mask&(1<<j)) or 'none'
            metrics.append(dict(mask=mask,signed_channels=label,group=group,n=len(pred),MAE=float(abs(pred-truth).mean()),zero_labels=int((truth==0).sum())))
            for i in range(len(pred)):predictions.append(dict(mask=mask,group=group,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
        print('signed subset',mask,label,flush=True)
    pr=pd.DataFrame(predictions);met=pd.DataFrame(metrics)
    old=pd.read_csv(BASE.parent/'operation_order_v1/direction_metrics.csv')
    for mask,name in [(0,'magnitude'),(7,'signed')]:
        assert np.allclose(met[met['mask'].eq(mask)].sort_values('group').MAE,
                           old[old.model.eq(name)].sort_values('group').MAE,rtol=1e-12,atol=1e-10)
    contributions=[];marginals=[];months=[];stops=[];leave_day=[];interaction=[];rng=np.random.default_rng(42)
    for group,part in pr.groupby('group'):
        pivot=part.pivot(index=['array_row','day'],columns='mask',values='prediction')
        truth=part.drop_duplicates('array_row').set_index(['array_row','day']).truth.reindex(pivot.index)
        error=pivot.sub(truth,axis=0).abs();phi=np.zeros((len(error),3))
        for j,name in enumerate(NAMES):
            for mask in range(8):
                if mask&(1<<j):continue
                size=mask.bit_count();weight=math.factorial(size)*math.factorial(2-size)/math.factorial(3)
                phi[:,j]+=weight*(error[mask]-error[mask|(1<<j)]).to_numpy()
                marginals.append(dict(group=group,channel=name,baseline_mask=mask,added_mask=mask|(1<<j),
                    MAE_reduction=float((error[mask]-error[mask|(1<<j)]).mean())))
            frame=pd.DataFrame(dict(day=error.index.get_level_values('day'),candidate=-phi[:,j],reference=np.zeros(len(error))))
            low,high=bootstrap_difference(frame,rng)
            contributions.append(dict(group=group,channel=name,Shapley_MAE_reduction=float(phi[:,j].mean()),
                low=low,high=high,positive_windows_fraction=float((phi[:,j]>0).mean()),causal=False))
        assert np.allclose(phi.sum(1),(error[0]-error[7]).to_numpy(),atol=1e-9)
        total_gain=float((error[0]-error[7]).mean())
        for j in range(3):
            for k in range(j+1,3):
                for mask in range(8):
                    if mask&((1<<j)|(1<<k)):continue
                    cross=error[mask|(1<<j)]+error[mask|(1<<k)]-error[mask]-error[mask|(1<<j)|(1<<k)]
                    interaction.append(dict(group=group,pair=NAMES[j]+'+'+NAMES[k],background_mask=mask,
                        joint_extra_MAE_reduction=float(cross.mean()),physical_coupling_identified=False))
        audit=pd.DataFrame(dict(day=error.index.get_level_values('day'),truth=truth.to_numpy(),
            signed=error[7].to_numpy(),unsigned=error[0].to_numpy()))
        audit['month']=pd.to_datetime(audit.day).dt.strftime('%Y-%m')
        for month,v in audit.groupby('month'):
            months.append(dict(group=group,month=month,n=len(v),days=v.day.nunique(),signed_MAE=float(v.signed.mean()),
                unsigned_MAE=float(v.unsigned.mean()),gain_percent=float(100*(1-v.signed.mean()/v.unsigned.mean()))))
        for iszero,v in audit.groupby(audit.truth.eq(0)):
            stops.append(dict(group=group,future_T_zero=bool(iszero),n=len(v),signed_MAE=float(v.signed.mean()),
                unsigned_MAE=float(v.unsigned.mean()),absolute_error_reduction_sum=float((v.unsigned-v.signed).sum()),
                contributes_to_all_MAE_reduction=float((v.unsigned-v.signed).sum()/len(audit)),retrospective_only=True))
        for day,v in audit.groupby('day'):
            remaining=len(audit)-len(v);se=audit.signed.sum()-v.signed.sum();ue=audit.unsigned.sum()-v.unsigned.sum()
            if remaining:leave_day.append(dict(group=group,omitted_day=day,remaining_n=remaining,
                remaining_gain_percent=float(100*(1-se/ue))))
    tables={'metrics':met,'predictions':pr,'sign_contributions':pd.DataFrame(contributions),
            'sign_marginals':pd.DataFrame(marginals),'pair_interactions':pd.DataFrame(interaction),
            'monthly_audit':pd.DataFrame(months),'zero_label_audit':pd.DataFrame(stops),'leave_day_out':pd.DataFrame(leave_day)}
    for name,t in tables.items():t.to_csv(DEST/(name+'.csv'),index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    for (mask,group),v in pr.groupby(['mask','group']):
        assert len(v)=={'source_validation':800,'target_validation':1000,'target_evaluation':3000}[group]
        assert not v.array_row.duplicated().any() and np.isfinite(v.prediction).all() and v.prediction.ge(0).all()
        assert v.truth.eq(0).sum()=={'source_validation':2,'target_validation':5,'target_evaluation':8}[group]
    verification=dict(status='passed',new_neural_fits=0,actual_source_diagnostic_fits=8,new_conditions=6,
        deterministic_recomputations=2,prior_metrics_reproduced=6,prediction_rows_checked=len(pr),
        Shapley_efficiency_checked=True,original_zero_labels_retained=True,protocol_hash=ph,independent_final_test=False)
    (DEST/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(met[met.group.eq('target_evaluation')].to_string(index=False));print(pd.DataFrame(contributions).to_string(index=False));print(verification,flush=True)


if __name__=='__main__':main()
