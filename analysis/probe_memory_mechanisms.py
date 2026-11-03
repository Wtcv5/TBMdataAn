"""Predeclared information probes and matched-capacity neural mechanisms.

Ridge readouts are diagnostics only. All comparisons remain developmental.
Wrong-source controls use archives available at each query, never future data.
"""
import copy
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from train_memory_ablations import SOURCE, OUT, make_model as ablation_model

DEST=OUT/'mechanism_probes_v1'
SEEDS=[42,43,44,45,46]
KINDS=['self_memory','correct_source_memory','source_no_memory','source_loads_memory',
       'source_state_memory','wrong_source_recent_memory','wrong_source_random_memory']


def prepare():
    raw=dict(np.load(SOURCE/'development_dataset.npz'))
    mf=pd.read_csv(SOURCE/'query_manifest.csv',parse_dates=['query_time','source_maturity','label_maturity'])
    bins=mf.bin_id.to_numpy();maturity=mf.source_maturity.to_numpy(dtype='datetime64[ns]')
    query=mf.query_time.to_numpy(dtype='datetime64[ns]')
    recent=np.full(len(mf),-1,dtype=int);random_choice=recent.copy()
    rng=np.random.default_rng(3102026)
    for i in range(len(mf)):
        eligible=np.flatnonzero((maturity<=query[i])&(np.abs(bins-bins[i])>=20))
        if len(eligible):
            recent[i]=eligible[np.argmax(maturity[eligible])]
            random_choice[i]=rng.choice(eligible)
    keep=(recent>=0)&(random_choice>=0)
    records=[]
    for i in np.flatnonzero(keep):
        for name,j in [('recent',recent[i]),('random',random_choice[i])]:
            assert maturity[j]<=query[i] and abs(bins[j]-bins[i])*5>=100
            records.append(dict(query_index=i,query_bin=int(bins[i]),query_time=mf.query_time.iloc[i],
                                policy=name,donor_index=int(j),donor_bin=int(bins[j]),
                                donor_maturity=mf.source_maturity.iloc[j],
                                separation_m=int(abs(bins[j]-bins[i])*5)))
    pd.DataFrame(records).to_csv(DEST/'wrong_source_manifest.csv',index=False)
    mf.assign(probe_included=keep).to_csv(DEST/'query_manifest.csv',index=False)
    return raw,mf,keep,recent,random_choice


def variant(raw,kind,recent,random_choice):
    a={k:torch.tensor(v,dtype=torch.bool if k=='memory_mask' else torch.float32)
       for k,v in raw.items() if k!='persistence'}
    if kind=='self_memory':
        for name in ['source','memory_source']:
            a[name]=torch.zeros_like(a[name]);a[name][...,4]=torch.linspace(0,1,5);a[name][...,5]=1
    if kind in ['source_loads_memory','source_state_memory']:
        channels=[2,3] if kind=='source_loads_memory' else [0,1]
        for name in ['source','memory_source']: a[name][...,channels]=0
    if kind.startswith('wrong_source_'):
        choice=recent if kind=='wrong_source_recent_memory' else random_choice
        safe=np.maximum(choice,0)
        a['source']=torch.tensor(raw['source'][safe],dtype=torch.float32)
        # Historical support records stay correct; only the currently queried
        # front-of-tunnel archive is spatially displaced.
    return a


def make_model(kind):
    return ablation_model('source_attention_matched' if kind=='source_no_memory' else 'context_memory_matched')


def take(a,ix):return {k:v[ix] for k,v in a.items()}


def fit(kind,seed,a,train,val):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=make_model(kind);optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    loss=nn.SmoothL1Loss();best=float('inf');state=None;stale=0;log=[]
    for epoch in range(1,151):
        model.train();total=0
        for ix in np.array_split(np.random.permutation(train),max(1,int(np.ceil(len(train)/16)))):
            b=take(a,ix);l=loss(model(b),b['y']);optimizer.zero_grad();l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=l.item()*len(ix)
        model.eval()
        with torch.no_grad():vl=loss(model(take(a,val)),a['y'][val]).item()
        log.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=vl))
        if vl<best-1e-5:best=vl;state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=20:break
    model.load_state_dict(state)
    torch.save(dict(kind=kind,seed=seed,state_dict=state),DEST/'models'/f'{kind}_{seed}.pt')
    pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
    return model,len(log)


def features(a,kind):
    """Training-scaled summary readout, without learning another representation."""
    h=a['history'].numpy();s=a['source'].numpy();my=a['memory_y'].numpy();mm=a['memory_mask'].numpy()
    rows=[]
    for i in range(len(h)):
        hv=h[i,h[i,:,-1]>0,:4];sv=s[i,s[i,:,-1]>0,:4];v=my[i,mm[i]]
        hist=np.r_[hv[-1],hv.mean(0),hv.std(0),hv[-1]-hv[0]]
        source=np.r_[sv.mean(0),sv.std(0),sv[-1]-sv[0]]
        memory=np.r_[v.mean(0),v.std(0)]
        if kind=='source_no_memory':memory*=0
        rows.append(np.r_[hist,source,memory])
    return np.asarray(rows)


def main():
    started=time.perf_counter();torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'logs').mkdir(exist_ok=True)
    raw,mf,keep,recent,random_choice=prepare()
    base=json.loads((SOURCE/'config.json').read_text(encoding='utf-8'))
    ym=np.array(base['label_log_mean']);ys=np.array(base['label_log_std'])
    ids={s:np.flatnonzero(keep&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    hashes={k:hashlib.sha256((SOURCE/k).read_bytes()).hexdigest() for k in ['development_dataset.npz','query_manifest.csv','config.json']}
    config=dict(seeds=SEEDS,variants=KINDS,split_counts={k:len(v) for k,v in ids.items()},
                excluded_no_causal_wrong_source=int((~keep).sum()),source_hashes=hashes,
                neural_capacity='memory variants7140, no_memory7145 gradient-participating parameters',
                neural_training='Same v0 optimizer, F/T loss, max150 epochs, validation early stopping20',
                ridge='Diagnostic readout only, StandardScaler fit train; Ridge alpha10 fixed before fit',
                ranking='Validation torque MAE only; evaluation is a previously inspected developmental set, all probes reported',
                controls='Wrong source >=100m away and matured before query; recent and one fixed random donor policy',
                limitations=['Not final novel-algorithm validation','One pair, 5m candidate positions, correlated small samples',
                             'Same support labels in all memory variants; no_memory omits them',
                             'Source channel removal tests predictive information, not geological or control causality',
                             'Historical support source stays correct in wrong-current-source controls',
                             'Initial v0 scaler retained, including three removed training queries; no heldout statistics',
                             'Different capacities may differ in optimization; counts alone do not guarantee fairness'])
    (DEST/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    metrics=[];predictions=[];runs=[]
    def record(family,kind,seed,pred,ix,split):
        truth=np.expm1(raw['y'][ix]*ys+ym)
        for j,target in enumerate(['F','T']):
            err=pred[:,j]-truth[:,j];baseline=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
            metrics.append(dict(family=family,model=kind,seed=seed,split=split,target=target,n=len(ix),
                                MAE=float(np.abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),
                                skill_percent=float(100*(1-np.abs(err).mean()/baseline))))
        for j,i in enumerate(ix):
            predictions.append(dict(family=family,model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),
                                    F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
    for split in ['validation','evaluation']:
        ix=ids[split];record('baseline','persistence',0,raw['persistence'][ix],ix,split)
    print('DATA',config['split_counts'],flush=True)
    for kind in KINDS:
        a=variant(raw,kind,recent,random_choice)
        x=features(a,kind);scaler=StandardScaler().fit(x[ids['train']])
        ridge=Ridge(alpha=10.).fit(scaler.transform(x[ids['train']]),raw['y'][ids['train']])
        for split in ['validation','evaluation']:
            ix=ids[split];z=ridge.predict(scaler.transform(x[ix]));pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
            record('ridge_probe',kind,0,pred,ix,split)
        for seed in SEEDS:
            model,epochs=fit(kind,seed,a,ids['train'],ids['validation'])
            model.eval()
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=model(take(a,ix)).numpy();pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                    record('neural',kind,seed,pred,ix,split)
            model.zero_grad();model(take(a,ids['train'][:2])).sum().backward()
            count=sum(p.numel() for p in model.parameters() if p.grad is not None)
            assert abs(count-7140)<=10
            runs.append(dict(model=kind,seed=seed,epochs=epochs,parameters_with_gradient=count))
            print(kind,seed,'epochs',epochs,'elapsed',round(time.perf_counter()-started,1),flush=True)
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics)
    summary=m.groupby(['family','model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),
                skill_mean=('skill_percent','mean'),runs=('seed','size')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    rank=summary[summary.family.eq('neural')&summary.split.eq('validation')&summary.target.eq('T')].sort_values('MAE_mean')
    rank.to_csv(DEST/'validation_torque_ranking.csv',index=False)
    assert all(hashlib.sha256((SOURCE/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(trained_runs=len(runs),elapsed_seconds=time.perf_counter()-started,
                                                        source_hashes_unchanged=True),indent=2),encoding='utf-8')
    print('VALIDATION RANKING',rank.to_string(index=False),flush=True)
    print(summary[summary.split.eq('evaluation')&summary.target.eq('T')].to_string(index=False),flush=True)


if __name__=='__main__':main()
