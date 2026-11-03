"""Plain context baselines on the original153 queries; not a novelty claim."""
import copy
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from train_memory_ablations import make_model
from prepare_segmented_context import DEST, OUT

KINDS=['short_baseline','latest_segment','all_segments']
SEEDS=[42,43,44,45,46]


class ContextModel(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.base=make_model('source_attention_matched')
        if kind!='short_baseline':
            self.base.out=nn.Identity();self.out=nn.Sequential(nn.Linear(48,108),nn.GELU(),nn.Linear(108,2))

    def encode_segments(self,b):
        x=b['segments'];lengths=b['lengths'];bs,ns,nt,nf=x.shape
        if self.kind=='latest_segment':
            last=lengths.gt(0).sum(-1)-1;idx=torch.arange(bs)
            x=x[idx,last][:,None];lengths=lengths[idx,last][:,None];ns=1
        flat=x.reshape(bs*ns,nt,nf);ln=lengths.reshape(-1);valid=ln.gt(0)
        packed=pack_padded_sequence(flat[valid],ln[valid].cpu(),batch_first=True,enforce_sorted=False)
        # Each packed sequence starts with its own zero state: no segment carry.
        _,hidden=self.base.hist.gru(packed)
        states=torch.zeros(bs*ns,16,dtype=x.dtype,device=x.device);states[valid]=hidden[-1]
        states=states.reshape(bs,ns,16)
        return states,lengths

    def forward(self,b):
        if self.kind=='short_baseline':return self.base(b)
        h=self.base.hist(b['history']);src=b['source']
        score=(self.base.source_query(h)[:,None]*self.base.source_key(src)).sum(-1)/4
        w=score.masked_fill(~src[...,-1].bool(),-1e4).softmax(-1)
        current=(w[...,None]*self.base.source_value(src)).sum(1)
        states,lengths=self.encode_segments(b)
        context=states.sum(1)/lengths.gt(0).sum(-1,keepdim=True)
        return self.out(torch.cat([h,current,context],-1))


def main():
    torch.set_num_threads(2);start=time.perf_counter()
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    assert json.loads((DEST/'data_verification.json').read_text())['status']=='passed'
    mf=pd.read_csv(DEST/'query_manifest.csv');raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'));context=dict(np.load(DEST/'context_dataset.npz'))
    cfg=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'));ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    ids={s:np.flatnonzero(mf.probe_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    assert {s:len(ix) for s,ix in ids.items()}==dict(train=91,validation=30,evaluation=32)
    a={k:torch.tensor(raw[k],dtype=torch.float32) for k in ['history','source','y']}
    a.update(segments=torch.tensor(context['segments'],dtype=torch.float32),lengths=torch.tensor(context['lengths'],dtype=torch.long))
    def take(ix):return {k:v[ix] for k,v in a.items()}
    paths=[DEST/'query_manifest.csv',DEST/'context_dataset.npz',DEST/'data_config.json',OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/config.json',OUT/'mechanism_probes_v1/predictions.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config=dict(primary='all_segments',variants=KINDS,seeds=SEEDS,input_hashes=hashes,split_counts={s:len(ix) for s,ix in ids.items()},
                mechanism='Plain shared GRU per valid segment with zero initial state; uniform mean segment representations; nonlinear decoder with unchanged short-history/source readout',
                controls='5min source attention; latest continuous segment only; all valid30min segments. Same queries; baseline7145/context7158 active parameters',
                training='AdamW .002/.001, joint standardized log F/T SmoothL1, batches at most16, max150, validation patience20',
                decision='Evidence for added context requires lower mean torque MAE than BOTH controls in BOTH validation and development evaluation, >=3/5 paired seed wins each; report force regressions',
                caveat='Data representation screening with ordinary baselines, not proposed algorithmic novelty or independent final test')
    (DEST/'training_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    old=pd.read_csv(OUT/'mechanism_probes_v1/predictions.csv');metrics=[];predictions=[];runs=[]
    for kind in KINDS:
        for seed in SEEDS:
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);model=ContextModel(kind)
            if kind=='short_baseline':
                model.base.load_state_dict(torch.load(OUT/'mechanism_probes_v1/models'/f'source_no_memory_{seed}.pt',weights_only=True)['state_dict']);origin='reused_strong_baseline';epochs=0
            else:
                opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001);loss=nn.SmoothL1Loss();best=float('inf');saved=None;stale=0;log=[]
                for epoch in range(1,151):
                    model.train();total=0
                    for ix in np.array_split(np.random.permutation(ids['train']),6):
                        b=take(ix);l=loss(model(b),b['y']);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();total+=l.item()*len(ix)
                    model.eval()
                    with torch.no_grad():vl=loss(model(take(ids['validation'])),a['y'][ids['validation']]).item()
                    log.append(dict(epoch=epoch,train_loss=total/len(ids['train']),validation_loss=vl))
                    if vl<best-1e-5:best=vl;saved=copy.deepcopy(model.state_dict());stale=0
                    else:stale+=1
                    if stale>=20:break
                model.load_state_dict(saved);epochs=len(log);origin='trained_v1';pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            model.eval();torch.save(dict(state_dict=model.state_dict(),kind=kind,seed=seed),DEST/'models'/f'{kind}_{seed}.pt')
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=model(take(ix)).numpy();pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)));truth=np.expm1(raw['y'][ix]*ys+ym)
                    if kind=='short_baseline':
                        g=old[old.family.eq('neural')&old.model.eq('source_no_memory')&old.seed.eq(seed)&old.split.eq(split)].set_index('query_index').loc[ix]
                        assert np.allclose(pred,g[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                    for j,target in enumerate(['F','T']):
                        e=pred[:,j]-truth[:,j];base=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
                        metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-np.abs(e).mean()/base)))
                    for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
            model.zero_grad();model(take(ids['train'][:2])).sum().backward();count=sum(p.numel() for p in model.parameters() if p.grad is not None);assert abs(count-7145)/7145<.01
            runs.append(dict(model=kind,seed=seed,origin=origin,new_training_epochs=epochs,parameters_with_gradient=count))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,origin,'epochs',epochs,'parameters',count,'elapsed',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics);s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for ref in ['short_baseline','latest_segment']:
                gain=100*(1-t.all_segments.mean()/t[ref].mean());wins=int(t.all_segments.lt(t[ref]).sum());comparisons.append(dict(split=split,target=target,reference=ref,improvement_percent=gain,winning_seeds=wins,passes=bool(gain>0 and wins>=3)))
    c=pd.DataFrame(comparisons);c.to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_trained_runs=10,reused_runs=5,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True,added_context_criterion_passed=bool(c[c.target.eq('T')].passes.all())),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(c.to_string(index=False),flush=True)


if __name__=='__main__':main()
