"""Learned state/load interaction tests; preserve direct source-state information."""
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
DEST=OUT/'state_interaction_v1'
SEEDS=[42,43,44,45,46]
KINDS=['concat_control','conditional_film','multiplicative_interaction',
       'film_without_target_context','film_wrong_source_context','source_state_only']
PRIMARY='conditional_film'


class Interaction(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.hist=Encoder();self.state=nn.GRU(4,16,batch_first=True)
        self.source_state=nn.Sequential(nn.Linear(4,16),nn.GELU())
        self.source_load=nn.Sequential(nn.Linear(4,16),nn.GELU())
        if kind.startswith('film') or kind=='conditional_film':
            self.condition=nn.Sequential(nn.Linear(32,16),nn.GELU(),nn.Linear(16,32));width=55
        elif kind=='multiplicative_interaction':
            self.condition=nn.Sequential(nn.Linear(32,16),nn.GELU())
            self.product=nn.Sequential(nn.Linear(16,16),nn.GELU());width=59
        else:width=71
        self.out=nn.Sequential(nn.Linear(64,width),nn.GELU(),nn.Linear(width,2))
    def forward(self,b):
        h=self.hist(b['history']);state=self.state(b['history'][...,[2,3,4,5]])[0][:,-1]
        src=b['source'];valid=src[...,-1:];weights=valid/valid.sum(1,keepdim=True)
        ss=self.source_state(src[...,[2,3,4,5]])
        ll=src[...,[0,1,4,5]].clone()
        if self.kind=='source_state_only':ll[...,:2]=0
        load=self.source_load(ll)
        state_direct=(weights*ss).sum(1)
        if self.kind in ['concat_control','source_state_only']:read=(weights*load).sum(1)
        else:
            ts=torch.zeros_like(state) if self.kind=='film_without_target_context' else state
            cs=self.source_state(b['context_source'][...,[2,3,4,5]]) if self.kind=='film_wrong_source_context' else ss
            context=torch.cat([ts[:,None,:].expand(-1,5,-1),cs],-1)
            if self.kind=='multiplicative_interaction':read=(weights*self.product(self.condition(context)*load)).sum(1)
            else:
                gamma,beta=self.condition(context).chunk(2,-1)
                # All gamma/beta values come from a trained nonlinear network;
                # this modulates hidden load features, never two predictions.
                read=(weights*(load*(1+gamma)+beta)).sum(1)
        return self.out(torch.cat([h,state,state_direct,read],-1))


def take(a,ix):return {k:v[ix] for k,v in a.items()}


def fit(kind,seed,a,train,val):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    m=Interaction(kind);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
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
    torch.set_num_threads(2);started=time.perf_counter()
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'logs').mkdir(exist_ok=True)
    raw=dict(np.load(SOURCE/'development_dataset.npz'));mf=pd.read_csv(PROBES/'query_manifest.csv')
    donor=pd.read_csv(PROBES/'wrong_source_manifest.csv',parse_dates=['query_time','donor_maturity'])
    choice=np.zeros(len(mf),dtype=int)
    for r in donor[donor.policy.eq('random')].itertuples():
        assert r.donor_maturity<=r.query_time and r.separation_m>=100
        choice[r.query_index]=r.donor_index
    a={k:torch.tensor(raw[k],dtype=torch.float32) for k in ['history','source','y']}
    a['context_source']=torch.tensor(raw['source'][choice],dtype=torch.float32)
    ids={s:np.flatnonzero(mf.probe_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    cfg=json.loads((SOURCE/'config.json').read_text(encoding='utf-8'));ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [SOURCE/'development_dataset.npz',SOURCE/'config.json',PROBES/'query_manifest.csv',PROBES/'wrong_source_manifest.csv']}
    config=dict(primary_hypothesis=PRIMARY,seeds=SEEDS,variants=KINDS,input_hashes=hashes,
                split_counts={s:len(ix) for s,ix in ids.items()},
                mechanism='Per-source-position nonlinear target/source state context predicts hidden load feature gamma/beta; direct source n/v representation retained',
                protocol='Same v0 F/T loss, AdamW .002/.001, max150 epochs, validation patience20; validation torque mean ranking only',
                capacity='All gradient parameter counts within 1% of7127; decoder width compensates condition-network parameters',
                limitations=['Repeated development, not final untouched evaluation','Only one directional pair and correlated small sample',
                             'FiLM and multiplication are established operations, not a novelty claim',
                             'Learned feature modulation is not a physical machine-calibration law',
                             'Wrong context changes only modulation context; direct correct source n/v and F/T remain unchanged'])
    (DEST/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    metrics=[];predictions=[];runs=[]
    def record(kind,seed,pred,ix,split):
        truth=np.expm1(raw['y'][ix]*ys+ym)
        for j,target in enumerate(['F','T']):
            e=pred[:,j]-truth[:,j];base=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
            metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),
                                RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=float(100*(1-np.abs(e).mean()/base))))
        for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),
                                                        F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
    print('DATA',config['split_counts'],'PRIMARY',PRIMARY,flush=True)
    for kind in KINDS:
        for seed in SEEDS:
            m,epochs=fit(kind,seed,a,ids['train'],ids['validation']);m.eval()
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=m(take(a,ix)).numpy();pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                    record(kind,seed,pred,ix,split)
            m.zero_grad();m(take(a,ids['train'][:2])).sum().backward()
            count=sum(p.numel() for p in m.parameters() if p.grad is not None)
            assert abs(count-7127)/7127<.01
            runs.append(dict(model=kind,seed=seed,epochs=epochs,parameters_with_gradient=count))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,'epochs',epochs,'parameters',count,'elapsed',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics);summary=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean'),runs=('seed','size')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    rank=summary[summary.split.eq('validation')&summary.target.eq('T')].sort_values('MAE_mean');rank.to_csv(DEST/'validation_torque_ranking.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(trained_runs=len(runs),elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print('VALIDATION',rank.to_string(index=False),flush=True)
    print('EVALUATION',summary[summary.split.eq('evaluation')].to_string(index=False),flush=True)


if __name__=='__main__':main()
