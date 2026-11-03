"""Prepare fixed, day-balanced short-response transfer probes."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'outputs'
SOURCE=OUT/'response_knowledge_v1';DEST=OUT/'response_transfer_v1'
FIELDS=['F','T','n','v','n_set','v_set']


def eligible(d,vs,es):
    t=d.time.to_numpy(dtype='datetime64[ns]');sid=d.source_id.to_numpy();n=len(d);ix=np.arange(n)
    valid=d.core_valid.to_numpy();cmd=d.command_candidate.to_numpy();dt=np.diff(t)/np.timedelta64(1,'s')
    linked=(dt>0)&(dt<=60)&(sid[1:]==sid[:-1]);breaks=np.r_[True,~linked|~cmd[1:]|~cmd[:-1]]
    start=np.maximum.accumulate(np.where(breaks,ix,0));history=(ix-start>=3)&cmd&d.running.to_numpy()
    coreseg=np.cumsum(np.r_[True,~linked|~valid[1:]|~valid[:-1]])
    future=np.searchsorted(t,t+np.timedelta64(20,'s'),'left');safe=np.minimum(future,n-1);lag=(t[safe]-t)/np.timedelta64(1,'s')
    ok=history&(future<n)&(lag>=20)&(lag<=25)&valid[safe]&(coreseg[safe]==coreseg)
    phase=np.full(n,'purged',dtype=object);phase[(t<vs)&(t[safe]<vs)]='train';phase[(t>=vs)&(t<es)&(t[safe]<es)]='validation';phase[t>=es]='evaluation'
    return np.flatnonzero(ok),safe,phase


def thin(d,indices,future):
    # Ensure selected example observation intervals do not overlap, before
    # sampling any labels. Adjacent file switches also require chronology.
    t=d.time.to_numpy(dtype='datetime64[ns]');out=[];last=np.datetime64('1900-01-01')
    for i in indices:
        if t[i-3]>last:out.append(i);last=t[future[i]]
    return np.array(out,dtype=int)


def balanced(d,indices,budget,seed):
    if len(indices)<=budget:return np.sort(indices)
    rng=np.random.default_rng(seed);days=d.time.iloc[indices].dt.floor('D').to_numpy();groups=[]
    for day in np.unique(days):groups.append(list(rng.permutation(indices[days==day])))
    selected=[]
    while len(selected)<budget:
        for group in groups:
            if group:selected.append(group.pop())
            if len(selected)==budget:break
    return np.sort(np.array(selected,dtype=int))


def main():
    DEST.mkdir(exist_ok=True);config=json.loads((OUT/'engineering_transfer_v1/data_config.json').read_text())
    vs=np.datetime64(config['validation_start']);es=np.datetime64(config['evaluation_start'])
    hashes={};parts={};records=[];lineage=[]
    for machine in ['TBM10','TBM9']:
        path=SOURCE/f'{machine}_commands.parquet';hashes[str(path.relative_to(OUT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        d=pd.read_parquet(path);indices,future,phase=eligible(d,vs,es);t=d.time.to_numpy(dtype='datetime64[ns]')
        chosen={}
        if machine=='TBM10':
            train=indices[phase[indices]=='train'];days=np.unique(d.time.iloc[train].dt.floor('D').to_numpy());cut=days[int(len(days)*.8)]
            pretrain=train[d.time.iloc[train].dt.floor('D').to_numpy()<cut];preval=train[d.time.iloc[train].dt.floor('D').to_numpy()>=cut]
            chosen['source_train']=balanced(d,thin(d,pretrain,future),5000,20261030)
            chosen['source_validation']=balanced(d,thin(d,preval,future),800,20261031)
        else:
            for split,budget in [('train',100),('validation',1000),('evaluation',3000)]:
                pool=indices[phase[indices]==split];chosen['target_'+split]=balanced(d,thin(d,pool,future),budget,20261030)
        values=d[FIELDS].to_numpy(float)
        for group,ix in chosen.items():
            x=np.zeros((len(ix),4,7),dtype=np.float32);y=np.zeros(len(ix),dtype=np.float32);current=np.log1p(d['T'].iloc[ix].to_numpy());truth=d['T'].iloc[future[ix]].to_numpy()
            for j,i in enumerate(ix):
                history=np.arange(i-3,i+1);assert d.command_candidate.iloc[history].all()
                x[j,:,:6]=np.log1p(values[history]);x[j,:,6]=(t[history]-t[i])/np.timedelta64(1,'s')/60
                y[j]=np.log1p(truth[j])-current[j]
                records.append(dict(group=group,array_row=j,machine=machine,query_row=int(i),label_row=int(future[i]),source_id=int(d.source_id.iloc[i]),
                                    query_time=str(d.time.iloc[i]),history_start=str(d.time.iloc[i-3]),label_time=str(d.time.iloc[future[i]]),
                                    actual_horizon_seconds=float((t[future[i]]-t[i])/np.timedelta64(1,'s')),current_T=float(np.expm1(current[j])),future_T=float(truth[j]),
                                    day=str(d.time.iloc[i].date())))
                for offset,k in enumerate(history):lineage.append(dict(group=group,array_row=j,history_step=offset,machine=machine,cache_row=int(k),source_id=int(d.source_id.iloc[k]),source_row=int(d.row.iloc[k]),time=str(d.time.iloc[k])))
            parts[group+'_x']=x;parts[group+'_y']=y;parts[group+'_current_log_T']=current;parts[group+'_truth']=truth
    # Only the fixed100 target training labels/observations determine scaling.
    tx=parts['target_train_x'];mean=tx[:,:,:6].reshape(-1,6).mean(0);std=np.maximum(tx[:,:,:6].reshape(-1,6).std(0),.05)
    ym=float(parts['target_train_y'].mean());ys=max(float(parts['target_train_y'].std()),.05)
    for group in ['source_train','source_validation','target_train','target_validation','target_evaluation']:
        parts[group+'_x'][:,:,:6]=(parts[group+'_x'][:,:,:6]-mean)/std;parts[group+'_y']=(parts[group+'_y']-ym)/ys
    # Fixed within-day, within-split permutations of source command histories.
    mf=pd.DataFrame(records);permutations=[];rng=np.random.default_rng(20261101)
    for group in ['source_train','source_validation']:
        g=mf[mf.group.eq(group)];order=np.arange(len(g))
        for day,sub in g.groupby('day'):
            ix=sub.array_row.to_numpy();order[ix]=rng.permutation(ix)
        parts[group+'_shuffled_commands']=parts[group+'_x'][order,:,4:6].copy()
        for i,j in enumerate(order):permutations.append(dict(group=group,array_row=i,donor_array_row=int(j)))
    np.savez_compressed(DEST/'dataset.npz',**parts);mf.to_csv(DEST/'manifest.csv',index=False);pd.DataFrame(lineage).to_csv(DEST/'history_lineage.csv',index=False)
    pd.DataFrame(permutations).to_csv(DEST/'command_permutations.csv',index=False)
    counts=mf.groupby('group').agg(windows=('array_row','size'),days=('day','nunique'),first_query=('query_time','min'),last_label=('label_time','max'));counts.to_csv(DEST/'coverage.csv')
    assert len(parts['target_train_y'])==100
    assert pd.to_datetime(mf[mf.group.eq('source_validation')].label_time).max()<pd.to_datetime(mf[mf.group.eq('target_validation')].query_time).min()
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    cfg=dict(input_hashes=hashes,feature_order=FIELDS+['relative_time_minutes'],input_mean=mean.tolist(),input_std=std.tolist(),label_delta_mean=ym,label_delta_std=ys,
             target_label_budget=100,budget_sampling='Day-balanced fixed random sample after nonoverlapping full-observation-interval thinning; selection ignores torque outcomes',
             source_pretraining='5000 windows from first80% source training days; source validation last20% training days, up to800 windows; all before target validation',
             target_validation='Up to1000 day-balanced nonoverlapping windows',target_evaluation='Up to3000 day-balanced nonoverlapping windows',
             objective='Predict log1p future20..25s T minus log1p currentT; decode nonnegative raw torque',
             caveats=['Different response task from5m section means','Commands are candidate fields, not certified causal interventions','Day sampling and thinning reduce overlap but do not create independent tunnels','One fixed source-command permutation'])
    (DEST/'data_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8');print(counts.to_string(),flush=True)


if __name__=='__main__':main()
