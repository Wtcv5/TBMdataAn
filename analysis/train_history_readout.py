"""Final predeclared check of a learned historical-state readout."""
import copy
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_memory_ablations import make_model
from train_paired_memory import OUT

SOURCE=OUT/'long_history_v1'
DEST=OUT/'history_readout_v1'
KINDS=['final_state','uniform_readout','learned_readout']
SEEDS=[42,43,44,45,46]


class Readout(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.base=make_model('source_attention_matched')
        if kind=='final_state':return
        self.base.out=nn.Identity()
        if kind=='learned_readout':
            self.history_query=nn.Linear(32,16)
            self.history_key=nn.Linear(17,16)
        width=108 if kind=='uniform_readout' else 92
        self.out=nn.Sequential(nn.Linear(48,width),nn.GELU(),nn.Linear(width,2))

    def forward(self,b,return_weights=False):
        if self.kind=='final_state':return self.base(b)
        x=b['history'];states=self.base.hist.gru(x)[0];h=states[:,-1]
        src=b['source'];score=(self.base.source_query(h)[:,None]*self.base.source_key(src)).sum(-1)/4
        sw=score.masked_fill(~src[...,-1].bool(),-1e4).softmax(-1)
        current=(sw[...,None]*self.base.source_value(src)).sum(1)
        valid=x[...,-1].bool()
        if self.kind=='uniform_readout':weights=valid.to(x.dtype)/valid.sum(-1,keepdim=True)
        else:
            q=self.history_query(torch.cat([h,current],-1))
            k=self.history_key(torch.cat([states,x[...,4:5]],-1))
            weights=((q[:,None]*k).sum(-1)/4).masked_fill(~valid,-1e4).softmax(-1)
        history_read=(weights[...,None]*states).sum(1)
        result=self.out(torch.cat([h,current,history_read],-1))
        return (result,weights) if return_weights else result


def main():
    start=time.perf_counter();torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    mf=pd.read_csv(SOURCE/'query_manifest.csv');raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'))
    hs=dict(np.load(SOURCE/'history_dataset.npz'))
    cfg=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'))
    ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    a={'history':torch.tensor(hs['history_1800'],dtype=torch.float32),
       'source':torch.tensor(raw['source'],dtype=torch.float32),'y':torch.tensor(raw['y'],dtype=torch.float32)}
    ids={s:np.flatnonzero(mf.long_history_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    assert {s:len(ix) for s,ix in ids.items()}==dict(train=36,validation=8,evaluation=13)
    paths=[SOURCE/'query_manifest.csv',SOURCE/'history_dataset.npz',SOURCE/'predictions.csv',
           OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/config.json']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config=dict(primary='learned_readout',variants=KINDS,seeds=SEEDS,input_hashes=hashes,
                split_counts={s:len(ix) for s,ix in ids.items()},
                hypothesis='Direct access to earlier GRU states avoids forcing all historical information through its final state',
                mechanism='Query from current target state and source readout; keys from historical GRU states and actual relative time; masked softmax; nonlinear concatenated decoder',
                controls='Same30min128positions; final-state strong baseline; uniform historical-state readout; heads adjusted for active parameter counts',
                training='Same joint log-target SmoothL1; AdamW .002/.001; 3 batches of12; max150 epochs; validation patience20',
                decision='Continue this route only if learned readout has lower mean torque MAE than both controls in BOTH validation and developmental evaluation, with >=3 of5 paired seed wins for each comparison and split',
                caveat='Predeclared continuation criterion on explored data, not independent confirmation or proof of novelty')
    (DEST/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    def take(ix):return {k:v[ix] for k,v in a.items()}
    metrics=[];predictions=[];runs=[];weights=[]
    prior=pd.read_csv(SOURCE/'predictions.csv')
    for kind in KINDS:
        for seed in SEEDS:
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);model=Readout(kind)
            if kind=='final_state':
                model.base.load_state_dict(torch.load(SOURCE/'models'/f'long_128_{seed}.pt',weights_only=True)['state_dict'])
                origin='reused_long_history';r=pd.read_csv(SOURCE/'runs.csv');r=r[r.model.eq('long_128')&r.seed.eq(seed)].iloc[0];epochs=int(r.epochs);best_epoch=int(r.best_epoch)
            else:
                opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001);loss=nn.SmoothL1Loss()
                best=float('inf');state=None;stale=0;log=[];best_epoch=0
                for epoch in range(1,151):
                    model.train();total=0
                    for ix in np.array_split(np.random.permutation(ids['train']),3):
                        b=take(ix);l=loss(model(b),b['y']);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();total+=l.item()*len(ix)
                    model.eval()
                    with torch.no_grad():vl=loss(model(take(ids['validation'])),a['y'][ids['validation']]).item()
                    log.append(dict(epoch=epoch,train_loss=total/len(ids['train']),validation_loss=vl))
                    if vl<best-1e-5:best=vl;state=copy.deepcopy(model.state_dict());stale=0;best_epoch=epoch
                    else:stale+=1
                    if stale>=20:break
                model.load_state_dict(state);epochs=len(log);origin='trained_v1'
                pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            model.eval();torch.save(dict(state_dict=model.state_dict(),kind=kind,seed=seed),DEST/'models'/f'{kind}_{seed}.pt')
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];b=take(ix)
                    if kind=='final_state':z=model(b).numpy()
                    else:
                        z,w=model(b,return_weights=True);z=z.numpy();w=w.numpy()
                        older=b['history'][...,4].lt(-1).numpy()
                        for j,i in enumerate(ix):weights.append(dict(model=kind,seed=seed,split=split,query_index=int(i),older_weight=float(w[j,older[j]].sum()),padding_weight=float(w[j,~b['history'][j,:,-1].bool().numpy()].sum())))
                    pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)));truth=np.expm1(raw['y'][ix]*ys+ym)
                    if kind=='final_state':
                        p=prior[prior.model.eq('long_128')&prior.seed.eq(seed)&prior.split.eq(split)].set_index('query_index').loc[ix]
                        assert np.allclose(pred,p[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                    for j,target in enumerate(['F','T']):
                        e=pred[:,j]-truth[:,j];base=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
                        metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-np.abs(e).mean()/base)))
                    for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
            model.zero_grad();model(take(ids['train'][:2])).sum().backward();count=sum(p.numel() for p in model.parameters() if p.grad is not None)
            assert abs(count-7145)/7145<.01
            runs.append(dict(model=kind,seed=seed,origin=origin,epochs=epochs,best_epoch=best_epoch,parameters_with_gradient=count))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,origin,'epochs',epochs,'parameters',count,'elapsed',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False);pd.DataFrame(weights).to_csv(DEST/'history_weights.csv',index=False)
    m=pd.DataFrame(metrics);s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for ref in ['final_state','uniform_readout']:
                improvement=100*(1-t.learned_readout.mean()/t[ref].mean());wins=int(t.learned_readout.lt(t[ref]).sum())
                comparisons.append(dict(split=split,target=target,reference=ref,improvement_percent=improvement,winning_seeds=wins,passes=bool(improvement>0 and wins>=3)))
    comp=pd.DataFrame(comparisons);comp.to_csv(DEST/'comparisons.csv',index=False)
    decision=bool(comp[comp.target.eq('T')].passes.all())
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_trained_runs=10,reused_runs=5,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True,continue_history_readout_route=decision),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(comp.to_string(index=False));print('CONTINUE_ROUTE',decision,flush=True)


if __name__=='__main__':main()
