"""One frozen TBM5/6 five-input development experiment; no old task changes."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn

from prepare_response_transfer import balanced
from train_response_transfer import seed_all

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/outputs'
DEST=OUT/'twin56_regime_v1';CAP=OUT/'data_capacity_v1'
DIRECTIONS=['TBM5_to_TBM6','TBM6_to_TBM5'];SEEDS=list(range(42,47));BUDGETS=[100,500,1000]
GROUPS=['source_train','source_validation','target_train_100','target_train_500','target_train_1000','target_validation','target_evaluation']
KINDS=['base','regime','bias','uniform','random','lstm']
TARGETS={'G0':'base','G1':'base','R0':'regime','R1':'regime','R_reset':'regime','R_perm':'regime','B1':'bias','U1':'uniform','N1':'random','L0':'lstm','L1':'lstm'}
FROZEN={'GS':'base','RS':'regime','LS':'lstm'}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def core_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        if not key.startswith(('encoder.','head.')):continue
        x=value.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(tuple(x.shape)).encode());h.update(str(x.dtype).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()


class Predictor(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;hidden=21 if kind=='lstm' else 24
        self.encoder=(nn.LSTM if kind=='lstm' else nn.GRU)(5,hidden,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden,32),nn.GELU(),nn.Linear(32,1))
        if kind in ['regime','random']:
            self.correction=nn.Linear(24,4);nn.init.zeros_(self.correction.weight);nn.init.zeros_(self.correction.bias)
        elif kind=='bias':self.bias=nn.Parameter(torch.zeros(4))
        elif kind=='uniform':
            self.projection=nn.Linear(24,4,bias=False);self.readout=nn.Parameter(torch.zeros(4))

    def forward(self,x,r):
        state=self.encoder(x)[1];state=state[0] if self.kind=='lstm' else state;h=state[-1]
        z=self.head(h).squeeze(-1)
        if self.kind in ['regime','random']:z=z+self.correction(h).gather(1,r[:,None]).squeeze(1)
        elif self.kind=='bias':z=z+self.bias[r]
        elif self.kind=='uniform':z=z+(torch.tanh(self.projection(h))*self.readout).sum(1)
        return z


def intervention(state,model_id):
    result=copy.deepcopy(state)
    if model_id=='R_reset':
        result['correction.weight'].zero_();result['correction.bias'].zero_()
    elif model_id=='R_perm':
        for key in ['correction.weight','correction.bias']:result[key]=result[key][[1,2,3,0]].clone()
    assert core_hash(result)==core_hash(state)
    return result


def infer(model,x,r):
    model.eval()
    with torch.no_grad():return torch.cat([model(x[i:i+512],r[i:i+512]) for i in range(0,len(x),512)])


def decode(z,current,cfg):
    return torch.expm1(torch.clamp(current+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)).clamp(min=0)


def decode_numpy(z,current,cfg):return np.maximum(0,np.expm1(np.clip(current+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))


def prepare():
    DEST.mkdir(exist_ok=True)
    if (DEST/'protocol.json').exists():raise RuntimeError('Frozen protocol exists; do not overwrite')
    assert json.loads((CAP/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    protocol=dict(date='2026-11-02',task_id='twin56_regime_v1',scope='New five-input retrospective development task;not certified independent evaluation;old TBM9/10regime rejection preserved',
        primary_direction=DIRECTIONS[0],secondary_direction=DIRECTIONS[1],directions=DIRECTIONS,seeds=SEEDS,budgets=BUDGETS,
        inputs=['F','T','n','v','relative_time_minutes'],history_steps=4,horizon=[20,25],same_source=True,max_gap_seconds=60,retain_future_zero=True,
        normalization='Only sampled100target-training histories/labels;fixed across budgets. log1p4signals;time minutes unchanged;label std floor.05,input std floor.05.',
        splits='Use data_capacity_v1 input-time-only60/20/20target boundaries;source labels mature before targetvalidation history;source80/20active days. No prediction errors used.',
        sampling='Day-balanced fixed seed20261102, source5000/800,target100subset500subset1000/validation1000/evaluation3000;existing nonoverlap indexes. Same complete evaluation queues for all.',
        regime='Current-minus-mean-past3 absolute differences in standardized log history divided by source-training observationIQR,floor<=1e-8to1;Fn=max(F,n),T separate;source-training75pct thresholds;strict>;encoding0R1,1R3,2R2,3R4. No target/budget retuning.',
        architectures=dict(base=3065,regime=3165,bias=3069,uniform=3165,random=3165,lstm=3089),
        architecture_detail='GRU5to24+Linear24to32 GELU Linear32to1;regime4x(24+1)zero-output correction;bias4;uniform24to4noBias+tanh+4zeroReadout;LSTM5to21+21to32to1.',
        source_fit='Six kinds jointly learn own source models:SmoothL1standardized logdelta,AdamWlr.001wd.0001,batch128,max60,patience10,clip1,sourcevalidation same loss;seed reset per fit.',
        target_fit='All parameters train;raw torqueMAE/fixed100targettraining meanTorque,AdamWlr.0005wd.0001,batch16,max100,patience15,clip1,validation rawMAE,epoch0eligible;seed reset paired batch order.',
        target_models=TARGETS,frozen_models=FROZEN,
        factorial='G0,G1,R0,R1;I=(E_R0-E_R1)-(E_G0-E_G1),paired per-day uncertainty;do not compare R1onlytoG0.',
        head_controls='R1/R_reset/R_perm share exact same jointly trained source checkpoint per seed and direction. Only correction heads retained/zeroed/permuted[1,2,3,0];pre-adaptationcore and original head hashes equal. Save pre-adaptation states and all tensor checks.',
        random_control='Fixed no-label permutations within each split. Target nested-budget shells100,500minus100,1000minus500 permuted separately:exact class frequencies per budget and stable assignments for shared windows. Offline negative control only.',
        statistical='Ridgealpha1svd squared standardizeddelta;HistGBabsolute standardizeddelta,lr.1,7leaves,min10,L2.1,maxbins255,60source/100targetrounds,externalrawMAEprefix selection10/15patience. Target-only/source-only/equal-domain-weight source+target pooling,not neural fine-tuning. Deterministic fits once.',
        primary='Budget100TBM5toTBM6:R1validationMAE<G1;development relativeMAEimprovement>=2pct;development not worse thanP,GS,validation-selected nonregimeBstar. Threshold is a development-design target,not engineering tolerance.',
        mechanism='R1beatsB1,U1,N1invalidation/development;factorialIpositive;R1beatsR_reset,R_permbothsplits. Allcontrasts reported with day-block intervals;positive means with intervals crossing0 remain uncertain.',
        secondary='Reverse direction and500/1000budgets are preset scope analyses;do not rescue failed primary by another budget/direction/month. No allseedwin/pvalueonly gate.',
        reporting='RawMAE/RMSE/R2,persistence skill,allfourregimes,zeros,monthly,seed variation,shared paired1000daybootstraps seed20261102. Never average raw errors across machines or ensemble predictions implicitly.',
        selection='Bstar amongP,G0,G1,GS,L0,L1,LS,Ridge/HistGBtarget/source/pool by meanvalidationMAE;lexicalIDties. Neural replay seed chosen validationonly;all5seed outcomes retained.',
        expected_new_source_fits=60,expected_new_target_fits=330,expected_new_neural_fits=390,expected_statistical_fits=28,previous_neural_fits=651,expected_total_if_completed=1041,
        stopping='One complete fixed suite;no head/threshold/loss/hyperparameter search after development;old task and failures kept;no independent acceptance claim.',
        TBM8='Separate later source-before-target seven-input development extension;not executed or scored in this suite.')
    write(DEST/'protocol.json',protocol)
    pairs=pd.read_csv(CAP/'pair_feasibility.csv');hashes={};coverage=[];lineage=[];intervention_checks=[]
    for direction in DIRECTIONS:
        src,tgt=direction.split('_to_');folder=DEST/direction;folder.mkdir(exist_ok=True)
        p=pairs[pairs.source.eq(src)&pairs.target.eq(tgt)&pairs['mode'].eq('core4')&pairs.horizon_seconds.eq(20)].iloc[0]
        vs=pd.Timestamp(p.validation_start);es=pd.Timestamp(p.evaluation_start)
        parts={};records=[]
        for machine,role in [(src,'source'),(tgt,'target')]:
            cp=CAP/f'{machine}_capacity.parquet';wp=CAP/f'{machine}_core4_20s_windows.csv'
            hashes[str(cp)]=sha(cp);hashes[str(wp)]=sha(wp)
            d=pd.read_parquet(cp);w=pd.read_csv(wp,parse_dates=['history_start','query_time','label_time'])
            if role=='source':
                mature=w[w.label_time.lt(vs)];days=np.sort(mature.day.unique());cut=days[int(len(days)*.8)]
                pools={'source_train':mature[mature.day.lt(cut)],'source_validation':mature[mature.day.ge(cut)]};limits={'source_train':5000,'source_validation':800}
            else:
                train=w[w.label_time.lt(vs)]
                pools={f'target_train_{n}':train for n in BUDGETS}
                pools.update(target_validation=w[w.history_start.ge(vs)&w.label_time.lt(es)],target_evaluation=w[w.history_start.ge(es)])
                limits={f'target_train_{n}':n for n in BUDGETS};limits.update(target_validation=1000,target_evaluation=3000)
            times=d.time.to_numpy(dtype='datetime64[ns]');vals=d[['F','T','n','v']].to_numpy(float)
            for group,pool in pools.items():
                query=balanced(d,pool.query_row.to_numpy(int),limits[group],20261102)
                chosen=pool.set_index('query_row').loc[query].reset_index();assert len(chosen)==limits[group]
                ix=chosen.query_row.to_numpy(int);lab=chosen.label_row.to_numpy(int);hist=ix[:,None]+np.arange(-3,1)[None,:]
                x=np.zeros((len(ix),4,5),np.float32);x[:,:,:4]=np.log1p(vals[hist]);x[:,:,4]=(times[hist]-times[ix,None])/np.timedelta64(1,'m')
                cur=np.log1p(vals[ix,1]);truth=vals[lab,1];y=np.log1p(truth)-cur
                parts[group+'_x']=x;parts[group+'_y']=y.astype(np.float32);parts[group+'_truth']=truth;parts[group+'_current_log_T']=cur
                for j,(i,k) in enumerate(zip(ix,lab)):
                    records.append(dict(group=group,array_row=j,machine=machine,query_row=int(i),label_row=int(k),source_id=int(d.source_id.iloc[i]),
                        history_start=str(d.time.iloc[i-3]),query_time=str(d.time.iloc[i]),label_time=str(d.time.iloc[k]),day=str(d.time.iloc[i].date())))
                    for offset,h in enumerate(range(i-3,i+1)):
                        lineage.append(dict(direction=direction,group=group,array_row=j,step=offset,machine=machine,source_id=int(d.source_id.iloc[h]),raw_row=int(d.row.iloc[h]),cache_row=h,time=str(d.time.iloc[h])))
        tx=parts['target_train_100_x'][:,:,:4].reshape(-1,4);mean=tx.mean(0);std=np.maximum(tx.std(0),.05)
        ym=float(parts['target_train_100_y'].mean());ys=max(float(parts['target_train_100_y'].std()),.05)
        cfg=dict(input_mean=mean.tolist(),input_std=std.tolist(),label_delta_mean=ym,label_delta_std=ys,
            target_loss_scale=max(float(parts['target_train_100_truth'].mean()),1),feature_order=protocol['inputs'],validation_start=str(vs),evaluation_start=str(es))
        for g in GROUPS:
            parts[g+'_x'][:,:,:4]=(parts[g+'_x'][:,:,:4]-mean)/std;parts[g+'_y']=(parts[g+'_y']-ym)/ys
        sx=parts['source_train_x'][:,:,:4].astype(float);iqr=np.diff(np.quantile(sx.reshape(-1,4),[.25,.75],axis=0),axis=0)[0];scale=np.where(iqr>1e-8,iqr,1.)
        def score(x):
            delta=np.abs(x[:,-1,:4]-x[:,:3,:4].mean(1))/scale
            return np.column_stack([delta[:,[0,2]].max(1),delta[:,1]])
        threshold=np.quantile(score(sx),.75,axis=0)
        mf=pd.DataFrame(records);random_ids={}
        for n in BUDGETS:
            query=set(mf[mf.group.eq(f'target_train_{n}')].query_row)
            if n>100:assert previous.issubset(query)
            previous=query
        for gi,g in enumerate(GROUPS):
            sc=score(parts[g+'_x'].astype(float));r=(sc[:,0]>threshold[0]).astype(np.int64)*2+(sc[:,1]>threshold[1]).astype(np.int64)
            parts[g+'_regime']=r
            if not g.startswith('target_train_'):random_ids[g]=np.random.default_rng(20261102+gi).permutation(r)
        parent=mf[mf.group.eq('target_train_1000')].sort_values('array_row').query_row.to_numpy();r=parts['target_train_1000_regime'];assigned=np.zeros(len(parent),np.int64)
        previous=set();rng=np.random.default_rng(20261102)
        for n in BUDGETS:
            current=set(mf[mf.group.eq(f'target_train_{n}')].query_row);shell=np.flatnonzero(np.isin(parent,list(current-previous)))
            assigned[shell]=rng.permutation(r[shell]);previous=current
        random_map=dict(zip(parent,assigned))
        for n in BUDGETS:
            g=f'target_train_{n}';q=mf[mf.group.eq(g)].sort_values('array_row').query_row.to_numpy();random_ids[g]=np.array([random_map[i] for i in q])
        for g in GROUPS:
            parts[g+'_random']=random_ids[g];assert np.array_equal(np.sort(random_ids[g]),np.sort(parts[g+'_regime']))
            sub=mf[mf.group.eq(g)].sort_values('array_row');assert (pd.to_datetime(sub.history_start).iloc[1:].to_numpy()>pd.to_datetime(sub.label_time).iloc[:-1].to_numpy()).all()
            for key,label in {0:'R1',1:'R3',2:'R2',3:'R4'}.items():
                chosen=sub.iloc[np.flatnonzero(parts[g+'_regime']==key)]
                coverage.append(dict(direction=direction,group=g,regime=label,n=len(chosen),days=chosen.day.nunique(),months=pd.to_datetime(chosen.query_time).dt.to_period('M').nunique()))
        assert pd.to_datetime(mf[mf.group.eq('source_validation')].label_time).max()<pd.to_datetime(mf[mf.group.eq('target_validation')].history_start).min()
        np.savez_compressed(folder/'dataset.npz',**parts);mf.to_csv(folder/'manifest.csv',index=False)
        write(folder/'data_config.json',cfg);write(folder/'group_config.json',dict(source_IQR=iqr.tolist(),scale=scale.tolist(),thresholds=threshold.tolist(),encoding={'0':'R1','1':'R3','2':'R2','3':'R4'}))
        for kind,count in protocol['architectures'].items():
            seed_all(42);model=Predictor(kind);assert sum(p.numel() for p in model.parameters())==count
            x=torch.tensor(parts['target_train_100_x'][:16]);r=torch.tensor(parts['target_train_100_regime'][:16])
            if kind in ['regime','bias','uniform','random']:
                state=model.encoder(x)[1][-1]
                with torch.no_grad():assert torch.equal(model(x,r),model.head(state).squeeze(-1))
        for name in ['dataset.npz','manifest.csv','data_config.json','group_config.json']:hashes[str(folder/name)]=sha(folder/name)
    pd.DataFrame(lineage).to_csv(DEST/'history_lineage.csv',index=False);pd.DataFrame(coverage).to_csv(DEST/'coverage.csv',index=False)
    for p in [CAP/'pair_feasibility.csv',Path(__file__),ROOT/'analysis/prepare_response_transfer.py',ROOT/'analysis/train_response_transfer.py']:hashes[str(p)]=sha(p)
    write(DEST/'preparation.json',dict(status='passed',input_hashes=hashes,protocol_hash=sha(DEST/'protocol.json'),new_neural_fits=0))
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)


def fit_neural(model,data,groups,cfg,train_group,val_group,source,seed):
    seed_all(seed);opt=torch.optim.AdamW(model.parameters(),lr=.001 if source else .0005,weight_decay=.0001)
    def objective(z,g):
        if source:return nn.functional.smooth_l1_loss(z,data[g+'_y'])
        return abs(decode(z,data[g+'_current_log_T'],cfg)-data[g+'_truth']).mean()
    initial=float(objective(infer(model,data[val_group+'_x'],groups[val_group]),val_group));best=float('inf') if source else initial
    saved=copy.deepcopy(model.state_dict());ep=0;stale=0;log=[]
    for epoch in range(1,61 if source else 101):
        model.train();order=np.random.permutation(len(data[train_group+'_x']));total=0.;batch=128 if source else 16
        for start in range(0,len(order),batch):
            ix=order[start:start+batch];z=model(data[train_group+'_x'][ix],groups[train_group][ix])
            loss=nn.functional.smooth_l1_loss(z,data[train_group+'_y'][ix]) if source else abs(decode(z,data[train_group+'_current_log_T'][ix],cfg)-data[train_group+'_truth'][ix]).mean()/cfg['target_loss_scale']
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();total+=float(loss.detach())*len(ix)
        val=float(objective(infer(model,data[val_group+'_x'],groups[val_group]),val_group));log.append(dict(epoch=epoch,train_loss=total/len(order),validation_objective=val))
        if val<best-1e-6:best=val;saved=copy.deepcopy(model.state_dict());ep=epoch;stale=0
        else:stale+=1
        if stale>=(10 if source else 15):break
    model.load_state_dict(saved);return log,dict(epochs=len(log),best_epoch=ep,initial_objective=initial,selected_objective=best)


def fit_stat(name,stage,budget,a,cfg):
    target=f'target_train_{budget}'
    train=['source_train'] if stage=='source' else [target] if stage=='target' else ['source_train',target]
    vg='source_validation' if stage=='source' else 'target_validation'
    x=np.concatenate([a[g+'_x'].reshape(len(a[g+'_x']),20) for g in train]);y=np.concatenate([a[g+'_y'] for g in train])
    weights=np.ones(len(x)) if len(train)==1 else np.r_[np.full(5000,len(x)/(2*5000)),np.full(budget,len(x)/(2*budget))]
    if name=='Ridge':return dict(name=name,estimator=Ridge(alpha=1.,solver='svd').fit(x,y,sample_weight=weights),stage=stage,budget=budget,selected_iteration=None),[]
    model=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.1,max_iter=60 if stage=='source' else 100,max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=.1,max_bins=255,early_stopping=False,random_state=42).fit(x,y,sample_weight=weights)
    best=float('inf');selected=None;stale=0;log=[]
    for i,z in enumerate(model.staged_predict(a[vg+'_x'].reshape(len(a[vg+'_x']),20)),1):
        mae=float(abs(decode_numpy(z,a[vg+'_current_log_T'],cfg)-a[vg+'_truth']).mean());log.append(dict(iteration=i,validation_MAE=mae))
        if mae<best-1e-6:best=mae;selected=i;stale=0
        else:stale+=1
        if stale>=(10 if stage=='source' else 15):break
    return dict(name=name,estimator=model,stage=stage,budget=budget,selected_iteration=selected,selected_validation_MAE=best),log


def predict_stat(pack,x,current,cfg):
    xx=x.reshape(len(x),20)
    if pack['name']=='Ridge':z=pack['estimator'].predict(xx)
    else:z=next(z for i,z in enumerate(pack['estimator'].staged_predict(xx),1) if i==pack['selected_iteration'])
    return decode_numpy(z,current,cfg)


def prediction_file(folder,key,predict,a):
    path=folder/'predictions'/f'{key}.csv'
    rows=[]
    for g in ['target_validation','target_evaluation']:
        pred=predict(g)
        assert np.isfinite(pred).all() and (pred>=0).all()
        rows.append(pd.DataFrame(dict(group=g,array_row=np.arange(len(pred)),truth=a[g+'_truth'],prediction=pred,persistence=np.expm1(a[g+'_current_log_T']))))
    pd.concat(rows,ignore_index=True).to_csv(path,index=False)


def train():
    prep=json.loads((DEST/'preparation.json').read_text(encoding='utf-8'))
    assert sha(DEST/'protocol.json')==prep['protocol_hash']
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    if (DEST/'run_complete.json').exists():print('Completed suite unchanged;use verifier.');return
    started=time.perf_counter();ledger=[]
    for direction in DIRECTIONS:
        folder=DEST/direction
        for name in ['models','logs','predictions','pre_adaptation']:(folder/name).mkdir(exist_ok=True)
        a=dict(np.load(folder/'dataset.npz'));cfg=json.loads((folder/'data_config.json').read_text(encoding='utf-8'))
        data={k:torch.tensor(v,dtype=torch.float32) for k,v in a.items() if not k.endswith(('_regime','_random'))}
        for seed in SEEDS:
            for kind in KINDS:
                key=f'source_{kind}_{seed}';path=folder/'models'/f'{key}.pt'
                seed_all(seed);model=Predictor(kind)
                groups={g:torch.tensor(a[g+('_random' if kind=='random' else '_regime')],dtype=torch.long) for g in GROUPS}
                if path.exists():ck=torch.load(path,weights_only=True);model.load_state_dict(ck['state_dict'])
                else:
                    log,meta=fit_neural(model,data,groups,cfg,'source_train','source_validation',True,seed)
                    pd.DataFrame(log).to_csv(folder/'logs'/f'{key}.csv',index=False)
                    ck=dict(state_dict=model.state_dict(),kind=kind,seed=seed,stage='source',**meta);torch.save(ck,path)
                ledger.append(dict(direction=direction,id='source_'+kind,budget=0,seed=seed,neural_fit=True,statistical_fit=False,epochs=ck['epochs']))
                if kind in ['base','regime','lstm']:
                    model_id={'base':'GS','regime':'RS','lstm':'LS'}[kind];key=f'{model_id}_{seed}'
                    prediction_file(folder,key,lambda g:decode(infer(model,data[g+'_x'],groups[g]),data[g+'_current_log_T'],cfg).numpy(),a)
                print(direction,'SOURCE',kind,seed,'seconds',round(time.perf_counter()-started,1),flush=True)
            for budget in BUDGETS:
                for model_id,kind in TARGETS.items():
                    key=f'{model_id}_b{budget}_{seed}';path=folder/'models'/f'{key}.pt'
                    groups={g:torch.tensor(a[g+('_random' if kind=='random' else '_regime')],dtype=torch.long) for g in GROUPS}
                    seed_all(seed);model=Predictor(kind)
                    if path.exists():ck=torch.load(path,weights_only=True);model.load_state_dict(ck['state_dict'])
                    else:
                        meta={}
                        if model_id not in ['G0','R0','L0']:
                            source=folder/'models'/f'source_{kind}_{seed}.pt';source_state=torch.load(source,weights_only=True)['state_dict']
                            initial=intervention(source_state,model_id);model.load_state_dict(initial)
                            meta=dict(source_checkpoint_sha256=sha(source),pre_core_sha256=core_hash(initial))
                            if model_id in ['R1','R_reset','R_perm']:
                                torch.save(dict(state_dict=initial,model_id=model_id,source_checkpoint_sha256=sha(source),pre_core_sha256=core_hash(initial)),folder/'pre_adaptation'/f'{key}.pt')
                        log,fitted=fit_neural(model,data,groups,cfg,f'target_train_{budget}','target_validation',False,seed)
                        pd.DataFrame(log).to_csv(folder/'logs'/f'{key}.csv',index=False)
                        ck=dict(state_dict=model.state_dict(),kind=kind,model_id=model_id,budget=budget,seed=seed,stage='target',**meta,**fitted);torch.save(ck,path)
                    ledger.append(dict(direction=direction,id=model_id,budget=budget,seed=seed,neural_fit=True,statistical_fit=False,epochs=ck['epochs']))
                    prediction_file(folder,key,lambda g:decode(infer(model,data[g+'_x'],groups[g]),data[g+'_current_log_T'],cfg).numpy(),a)
                print(direction,'TARGET',budget,seed,'seconds',round(time.perf_counter()-started,1),flush=True)
            pd.DataFrame(ledger).to_csv(DEST/'fit_ledger.csv',index=False)
        for name in ['Ridge','HistGB']:
            for stage,budget in [('source',0)]+[(s,b) for b in BUDGETS for s in ['target','pool']]:
                key=f'{name}_{stage}_b{budget}';path=folder/'models'/f'{key}.joblib'
                if path.exists():pack=joblib.load(path)
                else:
                    pack,log=fit_stat(name,stage,budget,a,cfg);joblib.dump(pack,path)
                    if log:pd.DataFrame(log).to_csv(folder/'logs'/f'{key}.csv',index=False)
                prediction_file(folder,key,lambda g:predict_stat(pack,a[g+'_x'],a[g+'_current_log_T'],cfg),a)
                ledger.append(dict(direction=direction,id=name+'_'+stage,budget=budget,seed=-1,neural_fit=False,statistical_fit=True,epochs=0))
        prediction_file(folder,'P',lambda g:np.expm1(a[g+'_current_log_T']),a)
        pd.DataFrame(ledger).to_csv(DEST/'fit_ledger.csv',index=False)
    assert sum(x['neural_fit'] for x in ledger)==390 and sum(x['statistical_fit'] for x in ledger)==28
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    write(DEST/'run_complete.json',dict(status='completed',new_neural_fits=390,new_statistical_fits=28,historical_neural_total=1041,protocol_hash=prep['protocol_hash'],elapsed_seconds=time.perf_counter()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','train']);args=parser.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2):(prepare if args.phase=='prepare' else train)()
