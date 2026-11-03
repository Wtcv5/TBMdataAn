"""Test explicit state-conditioned source-response reading on fixed probe data.

Primary hypothesis: target-state query / source-state keys / source-load values.
All other mechanisms are predeclared controls; no historical label memory.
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
from train_paired_memory import OUT, Encoder

SOURCE=OUT/'paired_memory_v0'
PROBES=OUT/'mechanism_probes_v1'
DEST=OUT/'state_reading_v1'
SEEDS=[42,43,44,45,46]
KINDS=['state_load_attention','state_joint_attention','full_feature_attention',
       'state_only_attention','uniform_load_reading','load_key_state_value','flat_source_mlp']
PRIMARY='state_load_attention'


def masked_channels(x,which):
    z=x.clone()
    if which=='state': z[...,:2]=0
    if which=='load': z[...,2:4]=0
    return z


class StateReading(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.hist=Encoder();self.state=nn.GRU(4,16,batch_first=True)
        if kind=='flat_source_mlp':
            self.out=nn.Sequential(nn.Linear(62,76),nn.GELU(),nn.Linear(76,2))
        else:
            self.value=nn.Sequential(nn.Linear(6,16),nn.GELU())
            if kind!='uniform_load_reading':
                self.query=nn.Linear(16,16);self.key=nn.Linear(6,16)
            width=95 if kind=='uniform_load_reading' else 87
            self.out=nn.Sequential(nn.Linear(48,width),nn.GELU(),nn.Linear(width,2))
    def forward(self,b,return_weights=False):
        h=self.hist(b['history'])
        state=self.state(b['history'][...,[2,3,4,5]])[0][:,-1]
        src=b['source']
        if self.kind=='flat_source_mlp':
            return self.out(torch.cat([h,state,src.reshape(len(src),-1)],-1))
        key_type='all';value_type='all'
        if self.kind in ['state_load_attention','uniform_load_reading']:
            key_type='state';value_type='load'
        elif self.kind=='state_joint_attention':key_type='state'
        elif self.kind=='state_only_attention':key_type='state';value_type='state'
        elif self.kind=='load_key_state_value':key_type='load';value_type='state'
        valid=src[...,-1].bool()
        if self.kind=='uniform_load_reading':w=valid.float()/valid.sum(-1,keepdim=True)
        else:
            q=self.query(state)
            score=(q[:,None,:]*self.key(masked_channels(src,key_type))).sum(-1)/4
            w=score.masked_fill(~valid,-1e4).softmax(-1)
        read=(w[...,None]*self.value(masked_channels(src,value_type))).sum(1)
        pred=self.out(torch.cat([h,state,read],-1))
        return (pred,w) if return_weights else pred


def take(a,ix):return {k:v[ix] for k,v in a.items()}


def fit(kind,seed,a,train,val):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    m=StateReading(kind);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
    loss=nn.SmoothL1Loss();best=float('inf');saved=None;stale=0;log=[]
    for epoch in range(1,151):
        m.train();total=0
        for ix in np.array_split(np.random.permutation(train),max(1,int(np.ceil(len(train)/16)))):
            b=take(a,ix);l=loss(m(b),b['y']);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=l.item()*len(ix)
        m.eval()
        with torch.no_grad():vl=loss(m(take(a,val)),a['y'][val]).item()
        log.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=vl))
        if vl<best-1e-5:best=vl;saved=copy.deepcopy(m.state_dict());stale=0
        else:stale+=1
        if stale>=20:break
    m.load_state_dict(saved)
    torch.save(dict(kind=kind,seed=seed,state_dict=saved),DEST/'models'/f'{kind}_{seed}.pt')
    pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
    return m,len(log)


def main():
    started=time.perf_counter();torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'logs').mkdir(exist_ok=True)
    raw=dict(np.load(SOURCE/'development_dataset.npz'))
    mf=pd.read_csv(PROBES/'query_manifest.csv')
    base=json.loads((SOURCE/'config.json').read_text(encoding='utf-8'))
    ym=np.array(base['label_log_mean']);ys=np.array(base['label_log_std'])
    ids={s:np.flatnonzero(mf.probe_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    a={k:torch.tensor(raw[k],dtype=torch.float32) for k in ['history','source','y']}
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [SOURCE/'development_dataset.npz',SOURCE/'config.json',PROBES/'query_manifest.csv']}
    cfg=dict(primary_hypothesis=PRIMARY,variants=KINDS,seeds=SEEDS,split_counts={s:len(ix) for s,ix in ids.items()},
             input_hashes=hashes,training='unchanged v0 AdamW lr.002 wd.001 SmoothL1 joint F/T, max150, val patience20',
             mechanism='Target n/v history GRU query; source n/v keys; source F/T values; nonlinear joint decoder',
             ranking='validation torque mean only; primary hypothesis fixed before fitting',
             constraints='No historical target label memory; all controls use same 91/30/32 queries and normalization',
             capacity='Gradient-participating parameter counts within 1% of 7145',
             limitations=['Repeated developmental evaluation, not untouched test','35 runs on same small correlated spatial sample',
                          'State channels are observed n/v, not verified control setpoints or geological labels',
                          'Attention is a learned compatibility score, not physical similarity or causality',
                          'Semantic key/value restriction itself is not proof of novel method effectiveness'])
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    metrics=[];predictions=[];runs=[]
    def record(kind,seed,pred,ix,split):
        truth=np.expm1(raw['y'][ix]*ys+ym)
        for j,target in enumerate(['F','T']):
            err=pred[:,j]-truth[:,j];baseline=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
            metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(err).mean()),
                                RMSE=float(np.sqrt(np.mean(err**2))),skill_percent=float(100*(1-np.abs(err).mean()/baseline))))
        for j,i in enumerate(ix):
            predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),
                                    F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
    print('DATA',cfg['split_counts'],'PRIMARY',PRIMARY,flush=True)
    for kind in KINDS:
        for seed in SEEDS:
            m,epochs=fit(kind,seed,a,ids['train'],ids['validation']);m.eval()
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=m(take(a,ix)).numpy();pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                    record(kind,seed,pred,ix,split)
            m.zero_grad();m(take(a,ids['train'][:2])).sum().backward()
            count=sum(p.numel() for p in m.parameters() if p.grad is not None)
            assert abs(count-7145)/7145<.01
            runs.append(dict(model=kind,seed=seed,epochs=epochs,parameters_with_gradient=count))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,'epochs',epochs,'parameters',count,'elapsed',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics)
    summary=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean'),runs=('seed','size')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    rank=summary[summary.split.eq('validation')&summary.target.eq('T')].sort_values('MAE_mean')
    rank.to_csv(DEST/'validation_torque_ranking.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(trained_runs=len(runs),elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print('VALIDATION',rank.to_string(index=False),flush=True)
    print('EVALUATION',summary[summary.split.eq('evaluation')].to_string(index=False),flush=True)


if __name__=='__main__':main()
