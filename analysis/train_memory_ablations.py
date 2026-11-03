"""Capacity and relationship ablations on the immutable v0 developmental data."""
import copy
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_paired_memory import Model, DIM, OUT

SOURCE=OUT/'paired_memory_v0'
DEST=OUT/'paired_memory_ablation_v1'
SEEDS=[42,43,44,45,46]
KINDS=['paired_memory','source_attention_matched','context_memory_matched',
       'paired_shuffled_source','paired_no_entry_state']


class WiderSourceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*DIM,157),nn.GELU(),nn.Linear(157,2))
    def forward(self,x): return self.net(x[:,:2*DIM])


def make_model(kind):
    if kind=='source_attention_matched':
        m=Model('source_attention');m.out=WiderSourceHead()
    elif kind=='context_memory_matched':
        m=Model('context_memory')
        m.context_value=nn.Sequential(nn.Linear(2,86),nn.GELU(),nn.Linear(86,DIM))
    else: m=Model('paired_memory')
    return m


def transformed(raw,kind):
    a={k:torch.tensor(v,dtype=torch.bool if k=='memory_mask' else torch.float32)
       for k,v in raw.items() if k!='persistence'}
    if kind=='paired_no_entry_state': a['memory_history']=torch.zeros_like(a['memory_history'])
    if kind=='paired_shuffled_source':
        rng=np.random.default_rng(20261030)
        x=a['memory_source'].clone()
        for i in range(len(x)):
            valid=np.flatnonzero(raw['memory_mask'][i])
            # Only permute inside this query's already mature support set.
            order=rng.permutation(valid)
            x[i,valid]=a['memory_source'][i,order]
        a['memory_source']=x
    return a


def take(a,ix): return {k:v[ix] for k,v in a.items()}


def fit(kind,seed,a,train,val):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=make_model(kind)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    loss=nn.SmoothL1Loss();best=float('inf');state=None;stale=0;log=[]
    for epoch in range(1,151):
        model.train();total=0
        for ix in np.array_split(np.random.permutation(train),max(1,int(np.ceil(len(train)/16)))):
            b=take(a,ix);l=loss(model(b),b['y']);optimizer.zero_grad();l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=l.item()*len(ix)
        model.eval()
        with torch.no_grad(): vl=loss(model(take(a,val)),a['y'][val]).item()
        log.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=vl))
        if vl<best-1e-5: best=vl;state=copy.deepcopy(model.state_dict());stale=0
        else: stale+=1
        if stale>=20: break
    model.load_state_dict(state)
    torch.save(dict(state_dict=state,kind=kind,seed=seed,dim=DIM),DEST/'models'/f'{kind}_{seed}.pt')
    pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
    return model,len(log)


def main():
    torch.set_num_threads(2);start=time.perf_counter()
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'logs').mkdir(exist_ok=True)
    config=json.loads((SOURCE/'config.json').read_text(encoding='utf-8'))
    raw=dict(np.load(SOURCE/'development_dataset.npz'))
    manifest=pd.read_csv(SOURCE/'query_manifest.csv')
    ym=np.array(config['label_log_mean']);ys=np.array(config['label_log_std'])
    ids={s:np.flatnonzero(manifest.split.eq(s)) for s in ['train','validation','evaluation']}
    oldm=pd.read_csv(SOURCE/'metrics.csv');oldp=pd.read_csv(SOURCE/'predictions.csv')
    metrics=[];predictions=[];counts=[];runs=[]
    def record(kind,seed,pred,ix,split):
        truth=np.expm1(raw['y'][ix]*ys+ym)
        for j,target in enumerate(['F','T']):
            err=pred[:,j]-truth[:,j]
            baseline=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean()
            metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),
                                MAE=float(np.abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),
                                skill_percent=float(100*(1-np.abs(err).mean()/baseline))))
        for j,i in enumerate(ix):
            predictions.append(dict(model=kind,seed=seed,split=split,bin_id=int(manifest.bin_id.iloc[i]),
                                    F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
    # Record hashes before fitting; never rebuild samples, splits, or scalers.
    hashes={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
            for name in ['development_dataset.npz','query_manifest.csv','config.json']}
    audit=dict(source_hashes=hashes,seeds=SEEDS,variants=KINDS,
               capacity_policy='Match gradient-participating parameter counts to original 7138: source7145, context7140; no inactive dummy-parameter padding',
               training='Same AdamW, learning rate, batch size, max epochs, validation patience and F/T loss as v0',
               data='Immutable v0 94/30/32 split, input and label standardization reused',
               shuffled_source='One fixed within-query mature-support permutation; same realization for all optimizer seeds',
               limitations=['Previously inspected developmental evaluation; no new untouched test',
                            'Five optimizer seeds are not five independent engineering cases',
                            'One fixed shuffle realization is a diagnostic, not a complete permutation test',
                            'Parameter-count matching does not imply identical functional capacity or tuning optimum'],
               torch_version=torch.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (DEST/'config.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    for kind in KINDS:
        a=transformed(raw,kind)
        for seed in SEEDS:
            if kind=='paired_memory' and seed in [42,43,44]:
                model=make_model(kind)
                model.load_state_dict(torch.load(SOURCE/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict'])
                shutil.copyfile(SOURCE/'models'/f'{kind}_{seed}.pt',DEST/'models'/f'{kind}_{seed}.pt')
                origin='reused_v0';epochs=len(pd.read_csv(SOURCE/'logs'/f'{kind}_{seed}.csv'))
            else:
                model,epochs=fit(kind,seed,a,ids['train'],ids['validation']);origin='trained_v1'
            model.eval()
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=model(take(a,ix)).numpy()
                    pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                    if origin=='reused_v0':
                        original=oldp[oldp.model.eq(kind)&oldp.seed.eq(seed)&oldp.split.eq(split)].set_index('bin_id')
                        expected=original.loc[manifest.bin_id.iloc[ix],['F_pred','T_pred']].to_numpy()
                        assert np.allclose(pred,expected,rtol=1e-6,atol=1e-3), 'Reused reference prediction mismatch'
                    record(kind,seed,pred,ix,split)
            b=take(a,ids['train'][:2]);model.zero_grad();model(b).sum().backward()
            count=sum(p.numel() for p in model.parameters() if p.grad is not None)
            counts.append(dict(model=kind,seed=seed,parameters_with_gradient=count,registered_parameters=sum(p.numel() for p in model.parameters())))
            if kind=='source_attention_matched': assert abs(count-7138)<=10
            if kind=='context_memory_matched': assert abs(count-7138)<=10
            runs.append(dict(model=kind,seed=seed,origin=origin,epochs=epochs))
            print(kind,seed,origin,'epochs',epochs,'active_params',count,'elapsed',round(time.perf_counter()-start,1),flush=True)
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False)
    pd.DataFrame(counts).to_csv(DEST/'parameter_counts.csv',index=False)
    pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics)
    summary=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean'),runs=('seed','size')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    comparison=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            table=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for other in KINDS[1:]:
                skill=100*(1-table.paired_memory/table[other])
                comparison.append(dict(split=split,target=target,comparator=other,
                                       paired_mean_relative_improvement_percent=skill.mean(),
                                       paired_win_seeds=int(skill.gt(0).sum()),seeds=len(skill)))
    pd.DataFrame(comparison).to_csv(DEST/'paired_comparisons.csv',index=False)
    assert all(hashlib.sha256((SOURCE/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
    complete=dict(elapsed_seconds=time.perf_counter()-start,new_trained_runs=sum(r['origin']=='trained_v1' for r in runs),
                  reused_runs=sum(r['origin']=='reused_v0' for r in runs),source_hashes_unchanged=True)
    (DEST/'run_complete.json').write_text(json.dumps(complete,indent=2),encoding='utf-8')
    print(summary[summary.split.eq('evaluation')].to_string(index=False),flush=True)
    print(pd.DataFrame(comparison).query("split=='evaluation'").to_string(index=False),flush=True)


if __name__=='__main__':main()
