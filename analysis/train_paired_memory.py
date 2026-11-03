"""First developmental neural paired-memory experiment on candidate 5 m cells.

Not a publication benchmark: one directional pair, candidate positioning and
previously explored data. No future labels in query inputs or support memory.
"""
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/outputs'
DEST=OUT/'paired_memory_v0'
WIDTH=5
HISTORY_S=300
HISTORY_N=32
MEMORY_N=32
DIM=16
SEEDS=[42,43,44]
VARIANTS=['self','source_attention','target_memory','context_memory','paired_memory']


def load_machine(machine, require_history=True):
    d=pd.read_parquet(OUT/'g0_layout_probe'/f'{machine}_position_candidates.parquet')
    parts=[]
    for path in sorted((OUT/'canonical').glob(f'{machine}-*.parquet')):
        g=pd.read_parquet(path,columns=['time','source_id','F','T','n','v','p'])
        g['row']=g.groupby('source_id',sort=False).cumcount()
        parts.append(g)
    c=pd.concat(parts,ignore_index=True)
    d=d.merge(c[['source_id','row','time','n','p']],on=['source_id','row'],how='left',suffixes=('','_core'),validate='one_to_one')
    assert d.time.eq(d.time_core).all(), 'source-row cache alignment failed'
    raw_n=d.n.to_numpy(float)
    vp=d.v/d.p.where(d.p>0)
    repair=(~np.isfinite(raw_n))|(raw_n>12)|(raw_n<0)
    d['n']=d.n.where(~repair,vp.where(vp.between(0,12)))
    d['n_vp_repaired']=repair&d.n.notna()
    finite=np.isfinite(d[['F','T','n','v']]).all(axis=1)
    d['signal_valid']=finite&(d[['F','T','n','v']]>=0).all(axis=1)&~d.time_conflict
    d['running']=d.signal_valid&(d[['F','T','n','v']]>0).all(axis=1)
    d=d.sort_values(['time','source_id','row'],kind='stable').reset_index(drop=True)
    ep=pd.read_csv(OUT/'g0_geometry_availability'/f'{machine}_cell_episodes_{WIDTH}m.csv',index_col='bin_id',
                   parse_dates=['entry_time','query_time','completion_time'])
    cells={}
    bins=np.floor(d.position_candidate/WIDTH)
    for key,ix in d[d.position_candidate.notna()].groupby(bins).groups.items():
        key=int(key)
        if key not in ep.index: continue
        e=ep.loc[key]
        if pd.isna(e.completion_time) or e.bounded_crossing!=True: continue
        g=d.loc[ix]
        g=g[g.time.ge(e.entry_time)&g.time.lt(e.completion_time)&g.running]
        if g.empty: continue
        ag=g.groupby('position_candidate')[['F','T','n','v']].mean()
        if len(ag)<4: continue  # at least 80% of the five exported integer positions
        token=np.zeros((WIDTH,6),dtype='float32')
        for pos,r in ag.iterrows():
            j=int(pos-key*WIDTH)
            if 0<=j<WIDTH:
                token[j,:4]=np.log1p(r[['F','T','n','v']].to_numpy(float))
                token[j,4]=j/(WIDTH-1)
                token[j,5]=1
        # Equal exported-position weighting, not time-row weighting.
        label=ag[['F','T']].mean().to_numpy(float)
        query=g.time.min()
        cells[key]=dict(token=token,label=label,query=query,completion=e.completion_time,
                        source_ids=sorted(map(int,g.source_id.unique())))
    times=d.time.to_numpy(dtype='datetime64[ns]')
    vals=d[['F','T','n','v']].to_numpy(float)
    valid=d.signal_valid.to_numpy()
    sids=d.source_id.to_numpy()
    def history(query):
        end=np.searchsorted(times,np.datetime64(query),side='right')
        start=np.searchsorted(times,np.datetime64(query-pd.Timedelta(seconds=HISTORY_S)),side='left')
        if end==0: return None
        ix=np.arange(start,end)
        ix=ix[(sids[ix]==sids[end-1])&valid[ix]]
        if len(ix)<4: return None
        # Invalid observations cannot be silently bridged.
        if not valid[ix[0]:end].all() or (sids[ix[0]:end]!=sids[end-1]).any(): return None
        if np.max(np.diff(times[ix])/np.timedelta64(1,'s'))>60: return None
        ix=ix[-HISTORY_N:]
        x=np.zeros((HISTORY_N,6),dtype='float32')
        x[-len(ix):,:4]=np.log1p(vals[ix])
        x[-len(ix):,4]=(times[ix]-np.datetime64(query))/np.timedelta64(1,'s')/HISTORY_S
        x[-len(ix):,5]=1
        return x,vals[ix[-1],:2].copy()
    if require_history:
        for key in list(cells):
            h=history(cells[key]['query'])
            if h is None: del cells[key]
            else: cells[key]['history'],cells[key]['last']=h
    return cells,dict(machine=machine,rows=len(d),n_vp_repaired_rows=int(d.n_vp_repaired.sum()),eligible_cells=len(cells))


def prepare():
    source,sa=load_machine('TBM10')
    target,ta=load_machine('TBM9')
    joint=sorted(set(source)&set(target))
    examples=[]
    for key in joint:
        t,s=target[key],source[key]
        q=t['query']
        if s['completion']>q: continue
        support=[j for j in joint if j!=key and max(target[j]['completion'],source[j]['completion'])<=q]
        support=sorted(support,key=lambda j:max(target[j]['completion'],source[j]['completion']))[-MEMORY_N:]
        if len(support)<4: continue
        examples.append(dict(key=key,query=q,completion=t['completion'],support=support))
    examples.sort(key=lambda z:z['query'])
    if len(examples)<30: raise RuntimeError(f'Only {len(examples)} qualified queries; not enough for this developmental split')
    n=len(examples); vtime=examples[int(n*.6)]['query']; etime=examples[int(n*.8)]['query']
    arrays={k:[] for k in ['history','source','memory_history','memory_source','memory_y','memory_mask','y','persistence']}
    manifest=[]
    for e in examples:
        key=e['key'];t=target[key];s=source[key]
        if e['query']<vtime and e['completion']<vtime: split='train'
        elif vtime<=e['query']<etime and e['completion']<etime: split='validation'
        elif e['query']>=etime: split='evaluation'
        else: continue
        mh=np.zeros((MEMORY_N,HISTORY_N,6),dtype='float32');ms=np.zeros((MEMORY_N,WIDTH,6),dtype='float32')
        my=np.zeros((MEMORY_N,2),dtype='float32');mask=np.zeros(MEMORY_N,dtype=bool)
        for i,j in enumerate(e['support']):
            assert target[j]['completion']<=e['query'] and source[j]['completion']<=e['query']
            mh[i]=target[j]['history'];ms[i]=source[j]['token'];my[i]=np.log1p(target[j]['label']);mask[i]=True
        for name,value in [('history',t['history']),('source',s['token']),('memory_history',mh),('memory_source',ms),
                           ('memory_y',my),('memory_mask',mask),('y',np.log1p(t['label'])),('persistence',t['last'])]: arrays[name].append(value)
        manifest.append(dict(bin_id=key,query_time=e['query'],label_maturity=e['completion'],source_maturity=s['completion'],split=split,
                             support_count=len(e['support']),support_bins=';'.join(map(str,e['support']))))
    a={k:np.asarray(v) for k,v in arrays.items()};mf=pd.DataFrame(manifest)
    train=mf.split.eq('train').to_numpy()
    if min(mf.split.value_counts().reindex(['train','validation','evaluation'],fill_value=0))<5:
        raise RuntimeError('A split has fewer than five cells')
    values=[]
    for k in ['history','source','memory_history','memory_source']:
        z=a[k][train]; values.append(z[...,-1]>0)
    pool=np.concatenate([a[k][train][values[i]][:,:4] for i,k in enumerate(['history','source','memory_history','memory_source'])])
    mean=pool.mean(axis=0);std=np.maximum(pool.std(axis=0),.05)
    for k in ['history','source','memory_history','memory_source']:
        z=a[k];valid=z[...,-1]>0
        z[...,:4]=np.where(valid[...,None],(z[...,:4]-mean)/std,0)
    ym=a['y'][train].mean(axis=0);ys=np.maximum(a['y'][train].std(axis=0),.05)
    a['y']=(a['y']-ym)/ys
    a['memory_y']=np.where(a['memory_mask'][...,None],(a['memory_y']-ym)/ys,0)
    mf.to_csv(DEST/'query_manifest.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(DEST/'development_dataset.npz',**a)
    config=dict(source=sa,target=ta,width_m=WIDTH,history_seconds=HISTORY_S,history_points=HISTORY_N,max_memory=MEMORY_N,
                min_support=4,feature_order=['F','T','n','v','relative_time_or_position','valid'],
                input_mean=mean.tolist(),input_std=std.tolist(),label_log_mean=ym.tolist(),label_log_std=ys.tolist(),
                split_counts=mf.split.value_counts().to_dict(),validation_start=str(vtime),evaluation_start=str(etime),
                task='equal observed-integer-position mean F/T over first-passage candidate 5 m cell, running observations only',
                n_repair='use cached exported n if finite and within [0,12], otherwise contemporaneous v/p within [0,12]; no all-period drive calibration',
                limitations=['Developmental evaluation on previously explored data; not final untouched test',
                             'Candidate spatial mapping and known coordinate anomaly remain uncertified',
                             'Only TBM10 to TBM9; source cells also require their own valid history in this prototype',
                             'No field-level reconstruction of all core channels; snapshot n repair only',
                             'Adjacent spatial cells correlated; no independent-machine significance claim',
                             'Memory models read identical matured support labels during replay; self/source-only models do not adapt weights',
                             'No offline phase labels, no interpolation, no future target controls',
                             '5 m selected for initial engineering prototype before fitting; not chosen by prediction score'])
    return a,mf,config,ym,ys


class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(6,DIM,batch_first=True)
    def forward(self,x): return self.gru(x)[0][:,-1]


class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.hist=Encoder();self.src=Encoder()
        self.source_query=nn.Linear(DIM,DIM)
        self.source_key=nn.Linear(6,DIM);self.source_value=nn.Sequential(nn.Linear(6,DIM),nn.GELU())
        self.query=nn.Sequential(nn.Linear(2*DIM,DIM),nn.GELU())
        self.key=nn.Sequential(nn.Linear(2*DIM,DIM),nn.GELU())
        self.relation=nn.Sequential(nn.Linear(2*DIM+2,2*DIM),nn.GELU(),nn.Linear(2*DIM,DIM))
        self.target_value=nn.Sequential(nn.Linear(DIM+2,2*DIM),nn.GELU(),nn.Linear(2*DIM,DIM))
        self.context_value=nn.Sequential(nn.Linear(2,DIM),nn.GELU())
        self.out=nn.Sequential(nn.Linear(3*DIM,2*DIM),nn.GELU(),nn.Linear(2*DIM,2))
    def forward(self,b):
        h=self.hist(b['history']);u=self.src(b['source']);zero=torch.zeros_like(h)
        current=zero;memory=zero
        if self.kind!='self':
            score=(self.source_query(h)[:,None,:]*self.source_key(b['source'])).sum(-1)/(DIM**.5)
            score=score.masked_fill(~b['source'][...,-1].bool(),-1e4)
            current=(score.softmax(-1)[...,None]*self.source_value(b['source'])).sum(1)
        if self.kind in ['target_memory','context_memory','paired_memory']:
            bs,ms,steps,feat=b['memory_history'].shape
            mh=self.hist(b['memory_history'].reshape(bs*ms,steps,feat)).reshape(bs,ms,DIM)
            mu=self.src(b['memory_source'].reshape(bs*ms,WIDTH,6)).reshape(bs,ms,DIM)
            if self.kind=='target_memory':
                q=self.query(torch.cat([h,zero],-1));k=self.key(torch.cat([mh,torch.zeros_like(mu)],-1))
                value=self.target_value(torch.cat([mh,b['memory_y']],-1))
            else:
                q=self.query(torch.cat([h,u],-1));k=self.key(torch.cat([mh,mu],-1))
                value=self.relation(torch.cat([mu,mh,b['memory_y']],-1)) if self.kind=='paired_memory' else self.context_value(b['memory_y'])
            scores=(q[:,None,:]*k).sum(-1)/(DIM**.5)
            weights=scores.masked_fill(~b['memory_mask'],-1e4).softmax(-1)
            memory=(weights[...,None]*value).sum(1)
        return self.out(torch.cat([h,current,memory],-1))


def batch(a,indices):
    return {k:v[indices] for k,v in a.items() if k not in ['persistence']}


def fit(kind,seed,a,train,val):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=Model(kind);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    loss=nn.SmoothL1Loss();best=float('inf');beststate=None;stale=0;epochlog=[]
    for epoch in range(1,151):
        model.train();total=0
        for ix in np.array_split(np.random.permutation(train),max(1,int(np.ceil(len(train)/16)))):
            b=batch(a,ix);pred=model(b);l=loss(pred,b['y']);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=l.item()*len(ix)
        model.eval()
        with torch.no_grad(): vl=loss(model(batch(a,val)),a['y'][val]).item()
        epochlog.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=vl))
        if vl<best-1e-5:best=vl;beststate=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=20:break
    model.load_state_dict(beststate)
    torch.save(dict(state_dict=beststate,kind=kind,seed=seed,dim=DIM),DEST/'models'/f'{kind}_{seed}.pt')
    pd.DataFrame(epochlog).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
    return model,epochlog


def main():
    started=time.perf_counter();torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'logs').mkdir(exist_ok=True)
    raw,mf,config,ym,ys=prepare()
    config.update(torch_version=torch.__version__,seeds=SEEDS,variants=VARIANTS,hidden_dim=DIM,
                  optimizer='AdamW lr=.002 weight_decay=.001',training='SmoothL1 standardized log targets; 150 epochs max; validation patience20',
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (DEST/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DATA',config['split_counts'],flush=True)
    a={k:torch.tensor(v,dtype=torch.bool if k=='memory_mask' else torch.float32) for k,v in raw.items()}
    ids={s:np.flatnonzero(mf.split.eq(s)) for s in ['train','validation','evaluation']}
    metrics=[];predictions=[]
    def record(kind,seed,pred,ix,split,params=0):
        truth=np.expm1(raw['y'][ix]*ys+ym)
        for j,target in enumerate(['F','T']):
            err=pred[:,j]-truth[:,j]
            baseline=np.mean(np.abs(raw['persistence'][ix,j]-truth[:,j]))
            metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(err).mean()),
                                RMSE=float(np.sqrt(np.mean(err**2))),skill_percent=float(100*(1-np.abs(err).mean()/baseline)),parameters=params))
        for k,i in enumerate(ix):
            predictions.append(dict(model=kind,seed=seed,split=split,bin_id=int(mf.bin_id.iloc[i]),query_time=mf.query_time.iloc[i],
                                    F_true=truth[k,0],T_true=truth[k,1],F_pred=pred[k,0],T_pred=pred[k,1]))
    for split in ['validation','evaluation']:
        ix=ids[split];record('persistence',0,raw['persistence'][ix],ix,split)
    for seed in SEEDS:
        for kind in VARIANTS:
            model,log=fit(kind,seed,a,ids['train'],ids['validation'])
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];z=model(batch(a,ix)).numpy()
                    pred=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                    record(kind,seed,pred,ix,split,sum(p.numel() for p in model.parameters()))
            print(kind,'seed',seed,'epochs',len(log),'elapsed',round(time.perf_counter()-started,1),flush=True)
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False)
    m=pd.DataFrame(metrics)
    summary=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean'),runs=('seed','size'),n=('n','first')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    print(summary[summary.split.eq('evaluation')].to_string(index=False),flush=True)
    (DEST/'run_complete.json').write_text(json.dumps(dict(elapsed_seconds=time.perf_counter()-started,trained_runs=len(SEEDS)*len(VARIANTS),
                                                       split_counts=config['split_counts']),indent=2),encoding='utf-8')


if __name__=='__main__':main()
