"""Fixed 30-minute versus five-minute history on identical eligible queries."""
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
from audit_long_history import DEST

KINDS=['short_32','short_128','long_128']
SEEDS=[42,43,44,45,46]


def main():
    start=time.perf_counter();torch.set_num_threads(2)
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    mf=pd.read_csv(DEST/'query_manifest.csv');raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'))
    histories=dict(np.load(DEST/'history_dataset.npz'))
    cfg=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'))
    ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    ids={s:np.flatnonzero(mf.long_history_included & mf.split.eq(s)) for s in ['train','validation','evaluation']}
    assert {s:len(ix) for s,ix in ids.items()}==dict(train=36,validation=8,evaluation=13)
    paths=[DEST/'query_manifest.csv',DEST/'history_dataset.npz',DEST/'coverage_config.json',
           OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/config.json']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config=dict(primary='long_128 versus short_128',variants=KINDS,seeds=SEEDS,input_hashes=hashes,
                split_counts={s:len(ix) for s,ix in ids.items()},
                model='Unchanged source_attention_matched, 7145 gradient-participating parameters',
                training='AdamW .002/.001; joint standardized log F/T SmoothL1; batch16; max150; validation patience20',
                comparison='Same36/8/13 queries, labels, source archives, scalers, optimizer and architecture; input length changes only',
                short32='Original5min/32positions',short128='5min/128positions; same temporal units as long',
                long128='30min/128positions; at most128 uniformly selected real observations',
                limitations=['Small continuous-history subset of repeatedly inspected development data',
                             'Changes real-observation count and temporal extent together; no structural novelty claim',
                             'No improvement guarantee; sample count fixed from coverage before training'])
    (DEST/'training_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    metrics=[];predictions=[];runs=[]
    for kind in KINDS:
        history=raw['history'] if kind=='short_32' else histories['history_300' if kind=='short_128' else 'history_1800']
        a={k:torch.tensor(raw[k],dtype=torch.float32) for k in ['source','y']}
        a['history']=torch.tensor(history,dtype=torch.float32)
        def take(ix):return {k:v[ix] for k,v in a.items()}
        for seed in SEEDS:
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
            model=make_model('source_attention_matched');opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
            loss=nn.SmoothL1Loss();best=float('inf');state=None;stale=0;log=[];best_epoch=0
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
            model.load_state_dict(state);model.eval()
            torch.save(dict(state_dict=state,kind=kind,seed=seed),DEST/'models'/f'{kind}_{seed}.pt')
            pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];pred=np.maximum(0,np.expm1(np.clip(model(take(ix)).numpy()*ys+ym,-20,20)))
                    truth=np.expm1(raw['y'][ix]*ys+ym)
                    for j,target in enumerate(['F','T']):
                        err=pred[:,j]-truth[:,j];base=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
                        metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),skill_percent=100*(1-np.abs(err).mean()/base)))
                    for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
            model.zero_grad();model(take(ids['train'][:2])).sum().backward()
            count=sum(p.numel() for p in model.parameters() if p.grad is not None);assert count==7145
            runs.append(dict(model=kind,seed=seed,epochs=len(log),best_epoch=best_epoch,parameters_with_gradient=count))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,'epochs',len(log),'elapsed',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics);s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index()
    s.to_csv(DEST/'summary.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_trained_runs=15,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(s.to_string(index=False),flush=True)


if __name__=='__main__':main()
