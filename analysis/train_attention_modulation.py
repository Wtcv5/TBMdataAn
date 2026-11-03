"""Test conditional value modulation on the strong existing attention backbone."""
import copy
import hashlib
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_memory_ablations import make_model as ablation_model
from train_paired_memory import OUT

SOURCE=OUT/'paired_memory_v0';PROBES=OUT/'mechanism_probes_v1';DEST=OUT/'attention_modulation_v1'
SEEDS=[42,43,44,45,46]
KINDS=['attention_baseline','attention_state_direct','attention_state_film',
       'attention_film_without_state','attention_film_wrong_state','attention_state_product']
PRIMARY='attention_state_film'


class AttentionModulation(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.base=ablation_model('source_attention_matched')
        if kind=='attention_baseline':return
        self.base.out=nn.Identity()
        self.source_state=nn.Sequential(nn.Linear(4,16),nn.GELU())
        if kind=='attention_state_direct':width=106
        elif kind=='attention_state_product':
            self.condition=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,16));width=99
        else:
            self.condition=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,32));width=94
        self.out=nn.Sequential(nn.Linear(48,width),nn.GELU(),nn.Linear(width,2))
    def forward(self,b):
        if self.kind=='attention_baseline':return self.base(b)
        h=self.base.hist(b['history']);src=b['source'];valid=src[...,-1:]
        score=(self.base.source_query(h)[:,None,:]*self.base.source_key(src)).sum(-1)/4
        w=score.masked_fill(~valid.squeeze(-1).bool(),-1e4).softmax(-1)
        value=self.base.source_value(src)
        state=src[...,[2,3,4,5]]
        direct=(valid*self.source_state(state)).sum(1)/valid.sum(1)
        if self.kind!='attention_state_direct':
            context=b['context_source'][...,[2,3,4,5]] if self.kind=='attention_film_wrong_state' else state
            if self.kind=='attention_film_without_state':
                context=context.clone();context[...,:2]=0
            if self.kind=='attention_state_product':value=value*self.condition(context)
            else:
                gamma,beta=self.condition(context).chunk(2,-1)
                value=value*(1+gamma)+beta
        read=(w[...,None]*value).sum(1)
        return self.out(torch.cat([h,read,direct],-1))


def take(a,ix):return {k:v[ix] for k,v in a.items()}


def fit(kind,seed,a,train,val):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    m=AttentionModulation(kind);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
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
    torch.set_num_threads(2);start=time.perf_counter();DEST.mkdir(exist_ok=True)
    (DEST/'models').mkdir(exist_ok=True);(DEST/'logs').mkdir(exist_ok=True)
    raw=dict(np.load(SOURCE/'development_dataset.npz'));mf=pd.read_csv(PROBES/'query_manifest.csv')
    donor=pd.read_csv(PROBES/'wrong_source_manifest.csv',parse_dates=['query_time','donor_maturity'])
    choice=np.zeros(len(mf),dtype=int)
    for r in donor[donor.policy.eq('random')].itertuples():
        assert r.donor_maturity<=r.query_time and r.separation_m>=100
        choice[r.query_index]=r.donor_index
    a={k:torch.tensor(raw[k],dtype=torch.float32) for k in ['history','source','y']}
    a['context_source']=torch.tensor(raw['source'][choice],dtype=torch.float32)
    ids={s:np.flatnonzero(mf.probe_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    c=json.loads((SOURCE/'config.json').read_text(encoding='utf-8'));ym=np.array(c['label_log_mean']);ys=np.array(c['label_log_std'])
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [SOURCE/'development_dataset.npz',SOURCE/'config.json',PROBES/'query_manifest.csv',PROBES/'wrong_source_manifest.csv']}
    cfg=dict(primary=PRIMARY,variants=KINDS,seeds=SEEDS,input_hashes=hashes,split_counts={s:len(ix) for s,ix in ids.items()},
             protocol='Same v0 normalization, joint F/T SmoothL1, AdamW .002/.001, 150 epochs max, validation patience20',
             mechanism='Unchanged ordinary cross-attention Q/K; learned state-conditioned modulation of full-feature V; retain source n/v direct branch',
             controls='Strong existing attention; direct-state branch only; state-removed condition; causal wrong condition; product interaction',
             capacity='Participating parameters within1% of7145, adjusted prediction head widths',
             ranking='Validation torque only; all developmental evaluation results retained',
             limitations=['Repeated previously observed developmental data','Small correlated one-pair sample',
                          'Feature modulation is established technique and not by itself novel','No independent field validation'])
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    oldp=pd.read_csv(PROBES/'predictions.csv');metrics=[];predictions=[];runs=[]
    def record(kind,seed,pred,ix,split):
        truth=np.expm1(raw['y'][ix]*ys+ym)
        for j,target in enumerate(['F','T']):
            e=pred[:,j]-truth[:,j];baseline=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
            metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),
                                RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=float(100*(1-np.abs(e).mean()/baseline))))
        for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),
                                                        F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
    print('DATA',cfg['split_counts'],'PRIMARY',PRIMARY,flush=True)
    for kind in KINDS:
        for seed in SEEDS:
            if kind=='attention_baseline':
                m=AttentionModulation(kind)
                m.base.load_state_dict(torch.load(PROBES/'models'/f'source_no_memory_{seed}.pt',weights_only=True)['state_dict'])
                torch.save(dict(kind=kind,seed=seed,state_dict=m.state_dict()),DEST/'models'/f'{kind}_{seed}.pt')
                origin='reused_strong_baseline';epochs=len(pd.read_csv(PROBES/'logs'/f'source_no_memory_{seed}.csv'))
            else:m,epochs=fit(kind,seed,a,ids['train'],ids['validation']);origin='trained_v1'
            m.eval()
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=m(take(a,ix)).numpy();pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                    if kind=='attention_baseline':
                        expected=oldp[oldp.family.eq('neural')&oldp.model.eq('source_no_memory')&oldp.seed.eq(seed)&oldp.split.eq(split)].set_index('query_index')
                        assert np.allclose(pred,expected.loc[ix,['F_pred','T_pred']].to_numpy(),rtol=1e-6,atol=1e-3)
                    record(kind,seed,pred,ix,split)
            m.zero_grad();m(take(a,ids['train'][:2])).sum().backward();count=sum(p.numel() for p in m.parameters() if p.grad is not None)
            assert abs(count-7145)/7145<.01
            runs.append(dict(model=kind,seed=seed,epochs=epochs,parameters_with_gradient=count,origin=origin))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,origin,'epochs',epochs,'parameters',count,'elapsed',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics);s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean'),runs=('seed','size')).reset_index()
    s.to_csv(DEST/'summary.csv',index=False)
    rank=s[s.split.eq('validation')&s.target.eq('T')].sort_values('MAE_mean');rank.to_csv(DEST/'validation_torque_ranking.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_trained_runs=25,reused_runs=5,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print('VALIDATION',rank.to_string(index=False),flush=True);print('EVALUATION',s[s.split.eq('evaluation')].to_string(index=False),flush=True)


if __name__=='__main__':main()
