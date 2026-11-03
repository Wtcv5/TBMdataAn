"""Final matched-capacity audit of independent twin-tunnel predictive value."""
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
from train_paired_memory import OUT, Encoder

DEST=OUT/'twin_value_audit_v1'
KINDS=['self_mlp','self_attention','twin_attention','wrong_twin_attention']
SEEDS=[42,43,44,45,46]


class SelfMLP(nn.Module):
    def __init__(self):
        super().__init__();self.hist=Encoder();self.out=nn.Sequential(nn.Linear(16,315),nn.GELU(),nn.Linear(315,2))
    def forward(self,b):return self.out(self.hist(b['history']))


def new_model(kind):return SelfMLP() if kind=='self_mlp' else make_model('source_attention_matched')


def features(raw,kind,donor):
    h=raw['history'];source=raw['source'].copy()
    if kind=='self_attention':
        # Same five attention slots as twin archive, populated only with already
        # available target observations. No new target inputs or parameters.
        source=np.zeros_like(source)
        for i,x in enumerate(h):
            valid=x[x[:,-1]>0]
            ix=np.unique(np.linspace(0,len(valid)-1,min(5,len(valid))).round().astype(int))
            source[i,-len(ix):]=valid[ix]
    elif kind=='wrong_twin_attention':source=raw['source'][donor].copy()
    return {'history':torch.tensor(h,dtype=torch.float32),'source':torch.tensor(source,dtype=torch.float32),'y':torch.tensor(raw['y'],dtype=torch.float32)}


def main():
    torch.set_num_threads(2);start=time.perf_counter();DEST.mkdir(exist_ok=True)
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    paths=[OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/config.json',
           OUT/'mechanism_probes_v1/query_manifest.csv',OUT/'mechanism_probes_v1/wrong_source_manifest.csv',OUT/'mechanism_probes_v1/predictions.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    raw=dict(np.load(paths[0]));lc=json.loads(paths[1].read_text(encoding='utf-8'));ym=np.array(lc['label_log_mean']);ys=np.array(lc['label_log_std'])
    mf=pd.read_csv(paths[2]);donors=pd.read_csv(paths[3],parse_dates=['query_time','donor_maturity']);donor=np.zeros(len(mf),dtype=int)
    for r in donors[donors.policy.eq('random')].itertuples():
        assert r.donor_maturity<=r.query_time and r.separation_m>=100;donor[r.query_index]=r.donor_index
    ids={s:np.flatnonzero(mf.probe_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    assert {s:len(ix) for s,ix in ids.items()}==dict(train=91,validation=30,evaluation=32)
    cfg=dict(primary='twin_attention',variants=KINDS,seeds=SEEDS,input_hashes=hashes,split_counts={s:len(ix) for s,ix in ids.items()},
             question='Does a correctly located, already available twin archive add reproducible predictive value beyond matched-capacity target-only baselines?',
             task='At a running start of candidate5m cell, forecast equal-observed-position mean running F/T over the first-passage cell; not instant control or geology classification',
             controls='Self MLP7139 active parameters; self attention/twin/wrong twin7145. All receive identical target5min history. Self attention reuses at most5 real target-history points; twin reads5 source positions. No memory labels or online adaptation.',
             training='Same joint standardized logF/T SmoothL1; AdamW .002/.001;6batches at most16; max150; validation patience20',
             decision='Support current twin mainline only if twin has lower mean torque MAE than BOTH self baselines and wrong twin in BOTH validation and evaluation with>=3/5 paired seed wins in each comparison',
             time_sensitivity='Remove each of4 contiguous query-order evaluation blocks in turn; descriptive robustness, not statistical confidence',
             caveats=['Previously inspected single-pair candidate spatial data; decision is development viability only',
                      'Parameter matching does not equal optimization fairness or independent replication',
                      'Self attention time-coordinate semantics differ from source spatial coordinate semantics',
                      'Wrong archive is one fixed causal random assignment >=100m; no geology causality interpretation',
                      'Same target input budget; twin necessarily has extra source measurements. Similar5slot and parameter budget, not identical information'])
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    mf.to_csv(DEST/'query_manifest.csv',index=False);old=pd.read_csv(paths[4]);metrics=[];predictions=[];runs=[]
    for kind in KINDS:
        a=features(raw,kind,donor)
        def take(ix):return {k:v[ix] for k,v in a.items()}
        for seed in SEEDS:
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);model=new_model(kind)
            if kind=='twin_attention':
                model.load_state_dict(torch.load(OUT/'mechanism_probes_v1/models'/f'source_no_memory_{seed}.pt',weights_only=True)['state_dict']);origin='reused_strong_baseline';epochs=0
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
                    ix=ids[split];pred=np.maximum(0,np.expm1(np.clip(model(take(ix)).numpy()*ys+ym,-20,20)));truth=np.expm1(raw['y'][ix]*ys+ym)
                    if kind=='twin_attention':
                        p=old[old.family.eq('neural')&old.model.eq('source_no_memory')&old.seed.eq(seed)&old.split.eq(split)].set_index('query_index').loc[ix]
                        assert np.allclose(pred,p[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                    for j,target in enumerate(['F','T']):
                        e=pred[:,j]-truth[:,j];base=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean();metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-np.abs(e).mean()/base)))
                    for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
            model.zero_grad();model(take(ids['train'][:2])).sum().backward();count=sum(p.numel() for p in model.parameters() if p.grad is not None);assert abs(count-7145)<=10
            runs.append(dict(model=kind,seed=seed,origin=origin,new_epochs=epochs,parameters_with_gradient=count));pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,origin,'epochs',epochs,'parameters',count,'elapsed',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics);s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for ref in ['self_mlp','self_attention','wrong_twin_attention']:
                gain=100*(1-t.twin_attention.mean()/t[ref].mean());wins=int(t.twin_attention.lt(t[ref]).sum());comparisons.append(dict(split=split,target=target,reference=ref,improvement_percent=gain,winning_seeds=wins,passes=bool(gain>0 and wins>=3)))
    c=pd.DataFrame(comparisons);c.to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_trained_runs=15,reused_runs=5,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True,current_twin_mainline_supported=bool(c[c.target.eq('T')].passes.all())),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(c.to_string(index=False),flush=True)


if __name__=='__main__':main()
