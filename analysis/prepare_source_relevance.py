"""Learn training-history relevance without observing heldout target states or labels."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

OUT=Path(__file__).resolve().parent/'outputs';BASE=OUT/'response_transfer_v1';DEST=OUT/'source_relevance_v1'
SELECTED=1000


def trajectory(x):
    span=np.maximum(x[:,-1,6]-x[:,0,6],1e-6)
    return np.concatenate([x[:,-1,:6],x[:,:,:6].mean(1),x[:,:,:6].std(1),(x[:,-1,:6]-x[:,0,:6])/span[:,None]],axis=1).astype(np.float32)


class DomainModel(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(24,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)


def folds(days):
    unique=sorted(set(days));lookup={day:i%3 for i,day in enumerate(unique)}
    return np.array([lookup[d] for d in days])


def round_robin(days,score,count):
    groups=[list(np.flatnonzero(days==day)[np.argsort(-score[days==day],kind='stable')]) for day in sorted(set(days))]
    result=[];depth=0
    while len(result)<count:
        for group in groups:
            if len(group)>depth:result.append(int(group[depth]))
            if len(result)==count:break
        depth+=1
    return np.sort(result)


def main():
    torch.set_num_threads(2);DEST.mkdir(exist_ok=True);(DEST/'selector_models').mkdir(exist_ok=True)
    raw=np.load(BASE/'dataset.npz');mf=pd.read_csv(BASE/'manifest.csv');sx=trajectory(raw['source_train_x']);tx=trajectory(raw['target_train_x'])
    sm=mf[mf.group.eq('source_train')].sort_values('array_row');tm=mf[mf.group.eq('target_train')].sort_values('array_row')
    sd=sm.day.to_numpy();td=tm.day.to_numpy();sf=folds(sd);tf=folds(td);scores=np.zeros(len(sx));details=[];logs=[]
    paths=[BASE/'dataset.npz',BASE/'manifest.csv',BASE/'data_config.json'];hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(source_budget=SELECTED,target_training_windows=100,
        relevance='Cross-fitted nonlinear source-vs-target-history discriminator; high target-origin logit ranks source histories as more target-like',
        features='24 current/mean/std/time-normalized-change summaries of existing six history channels; no future torque labels',
        split='Three interleaved query-day folds within each training domain; heldout source histories scored by a model excluding their days',
        fitting='24->16 GELU->1, balanced source/target BCE,AdamW .001/.001,max100epochs,domain-validation patience10',
        selection='Day-round-robin top1000 by out-of-fold relevance; controls random scores and within-day permuted relevance, same per-day quotas',
        caveat='Target-like input distribution is a hypothesis for response compatibility, not a guarantee or causal geological similarity')
    (DEST/'selection_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    for fold in range(3):
        train_s=sf!=fold;train_t=tf!=fold;val_s=~train_s;val_t=~train_t
        pool=np.r_[sx[train_s],tx[train_t]];mean=pool.mean(0);std=np.maximum(pool.std(0),.05)
        a=torch.tensor((sx-mean)/std);b=torch.tensor((tx-mean)/std)
        torch.manual_seed(20261031+fold);model=DomainModel();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);loss=nn.BCEWithLogitsLoss()
        best=float('inf');saved=None;stale=0
        for epoch in range(1,101):
            model.train();objective=(loss(model(a[train_s]),torch.zeros(int(train_s.sum())))+loss(model(b[train_t]),torch.ones(int(train_t.sum()))))/2
            optimizer.zero_grad();objective.backward();optimizer.step();model.eval()
            with torch.no_grad():vl=float((loss(model(a[val_s]),torch.zeros(int(val_s.sum())))+loss(model(b[val_t]),torch.ones(int(val_t.sum()))))/2)
            logs.append(dict(fold=fold,epoch=epoch,train_loss=float(objective.detach()),validation_loss=vl))
            if vl<best-1e-6:best=vl;saved=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
            if stale>=10:break
        model.load_state_dict(saved);model.eval()
        with torch.no_grad():scores[val_s]=model(a[val_s]).numpy()
        torch.save(dict(state_dict=saved,mean=torch.tensor(mean),std=torch.tensor(std),fold=fold),DEST/'selector_models'/f'fold_{fold}.pt')
        for i in np.flatnonzero(val_s):details.append(dict(array_row=int(i),day=sd[i],fold=fold,relevance_logit=float(scores[i])))
    rng=np.random.default_rng(20261103);random_score=rng.normal(size=len(sx));shuffled=scores.copy()
    for day in sorted(set(sd)):
        ix=np.flatnonzero(sd==day);shuffled[ix]=scores[rng.permutation(ix)]
    choices=dict(relevant=round_robin(sd,scores,SELECTED),random=round_robin(sd,random_score,SELECTED),shuffled=round_robin(sd,shuffled,SELECTED))
    # Identical day quotas keep source time coverage from explaining the contrast.
    quota=[pd.Series(sd[ix]).value_counts().sort_index() for ix in choices.values()]
    assert all(q.equals(quota[0]) for q in quota[1:])
    np.savez_compressed(DEST/'selection.npz',relevance=scores,random_scores=random_score,shuffled_scores=shuffled,source_folds=sf,target_folds=tf,**choices)
    pd.DataFrame(details).sort_values('array_row').to_csv(DEST/'relevance_scores.csv',index=False);pd.DataFrame(logs).to_csv(DEST/'selector_logs.csv',index=False)
    selected=[]
    for name,ix in choices.items():
        for i in ix:selected.append(dict(selection=name,array_row=int(i),source_query_time=sm.query_time.iloc[i],source_label_time=sm.label_time.iloc[i],day=sd[i],relevance=float(scores[i])))
    pd.DataFrame(selected).to_csv(DEST/'selected_source_manifest.csv',index=False)
    assert all(hashlib.sha256((BASE/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'selection_complete.json').write_text(json.dumps(dict(input_hashes=hashes,selector_fits=3,selected_source_windows=1000,source_days=len(set(sd)),equal_day_quotas=True,no_heldout_target_inputs=True,no_future_torque_labels=True),indent=2),encoding='utf-8')
    print(pd.DataFrame(selected).groupby('selection').agg(windows=('array_row','size'),days=('day','nunique'),mean_relevance=('relevance','mean')).to_string(),flush=True)


if __name__=='__main__':main()
