"""Screen conditional source-load deviations; statistical, not physical inference."""
import copy
import hashlib
import json
import random
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from train_memory_ablations import make_model
from train_paired_memory import OUT

DEST=OUT/'conditional_response_v1'
KINDS=['raw_source','state_only','conditional_deviation','matched_wrong_deviation']
SEEDS=[42,43,44,45,46]


def response_fit(source,indices):
    z=source[indices];z=z[z[...,-1]>0]
    return [HistGradientBoostingRegressor(loss='absolute_error',max_iter=80,max_leaf_nodes=7,
            min_samples_leaf=15,l2_regularization=1,max_bins=32,early_stopping=False,random_state=42).fit(z[:,2:4],z[:,j]) for j in range(2)]


def response_predict(models,source):
    output=np.zeros(source.shape[:-1]+(2,),dtype=np.float32);valid=source[...,-1]>0
    output[valid]=np.column_stack([m.predict(source[valid][:,2:4]) for m in models]);return output


def prepare():
    raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'))
    mf=pd.read_csv(OUT/'mechanism_probes_v1/query_manifest.csv',parse_dates=['query_time','source_maturity','label_maturity'])
    source=raw['source'];mask=source[...,-1]>0
    state=np.stack([s[ok,2:4].mean(0) for s,ok in zip(source,mask)])
    maturity=mf.source_maturity.to_numpy();query=mf.query_time.to_numpy();bins=mf.bin_id.to_numpy();donor=np.full(len(mf),-1,dtype=int);records=[]
    for i in np.flatnonzero(mf.probe_included):
        eligible=np.flatnonzero((maturity<=query[i])&(np.abs(bins-bins[i])>=20)&np.all(mask==mask[i],axis=1))
        if not len(eligible):continue
        distance=np.linalg.norm(state[eligible]-state[i],axis=1);j=int(eligible[np.argmin(distance)]);donor[i]=j
        records.append(dict(query_index=int(i),donor_index=j,query_time=str(mf.query_time.iloc[i]),donor_maturity=str(mf.source_maturity.iloc[j]),separation_m=int(abs(bins[j]-bins[i])*5),state_distance=float(distance.min())))
    mf['conditional_included']=mf.probe_included & (donor>=0)
    train=np.flatnonzero(mf.conditional_included&mf.split.eq('train'))
    ids={s:np.flatnonzero(mf.conditional_included&mf.split.eq(s)) for s in ['train','validation','evaluation']}
    assert {s:len(ix) for s,ix in ids.items()}==dict(train=86,validation=30,evaluation=32)
    assert mf.source_maturity.iloc[train].max()<mf.query_time.iloc[ids['validation']].min()
    models=response_fit(source,train);joblib.dump(models,DEST/'models/response_all_training.joblib')
    expected=response_predict(models,source);folds=[]
    # Grouped out-of-fold training features: no token from a query contributes
    # to the response surface used to transform that training query.
    for fold,held in enumerate(np.array_split(train,3)):
        fitted=np.setdiff1d(train,held);fm=response_fit(source,fitted);expected[held]=response_predict(fm,source[held])
        joblib.dump(fm,DEST/'models'/f'response_fold_{fold}.joblib')
        for i in held:folds.append(dict(query_index=int(i),fold=fold,fit_queries=len(fitted)))
    residual=np.where(mask[...,None],source[...,:2]-expected,0)
    transformed={};transformed['raw_source']=source.copy();transformed['state_only']=source.copy();transformed['state_only'][...,:2]=0
    transformed['conditional_deviation']=source.copy();transformed['conditional_deviation'][...,:2]=residual
    transformed['matched_wrong_deviation']=source.copy();transformed['matched_wrong_deviation'][...,:2]=residual[np.maximum(donor,0)]
    for value in transformed.values():value[~mask]=source[~mask]
    np.savez_compressed(DEST/'feature_dataset.npz',expected=expected,residual=residual,donor=donor,**transformed)
    mf.to_csv(DEST/'query_manifest.csv',index=False);pd.DataFrame(records).to_csv(DEST/'matched_donors.csv',index=False);pd.DataFrame(folds).to_csv(DEST/'response_folds.csv',index=False)
    response=[]
    for split,ix in ids.items():
        for j,target in enumerate(['F','T']):
            valid=mask[ix];truth=source[ix][...,j][valid];pred=expected[ix][...,j][valid]
            response.append(dict(split=split,target=target,n=len(truth),response_MAE=float(np.abs(pred-truth).mean()),
                                 residual_mean=float((truth-pred).mean()),training_mean_MAE=float(np.abs(truth-source[train][mask[train]][:,j].mean()).mean())))
    pd.DataFrame(response).to_csv(DEST/'source_response_metrics.csv',index=False)
    return raw,mf,ids,transformed


def main():
    torch.set_num_threads(2);start=time.perf_counter();DEST.mkdir(exist_ok=True)
    for n in ['models','logs']:(DEST/n).mkdir(exist_ok=True)
    paths=[OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/config.json',OUT/'mechanism_probes_v1/query_manifest.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config=dict(primary='conditional_deviation',variants=KINDS,seeds=SEEDS,input_hashes=hashes,
                split_counts=dict(train=86,validation=30,evaluation=32),
                source_response='Two fixed HistGB absolute-error response surfaces mapping standardized log n/v to standardized log F/T;80 iterations,7leaves,leaf15,l2=1,bins32; no target labels',
                crossfit='Three contiguous query-group folds for training transformations; final86-query surface for heldout transformations. Offline fitting, not sequential training-time replay.',
                models='All source_attention_matched with7145 active neural parameters; retrain every variant on same86queries',
                donor='Nearest mean source n/v among same-mask archives already matured at query and >=100m away; retain correct current source n/v, replace deviation channels only',
                training='Same joint logF/T SmoothL1, AdamW .002/.001, batchmax16,150epochs,validation patience20',
                decision='Conditional deviation must beat raw_source, state_only, matched_wrong_deviation in mean torque MAE in BOTH validation and evaluation with >=3/5 paired seed wins each',
                limitations=['Explored one-pair developmental data, no final test','n/v are observed responses, not proven exogenous controls',
                             'No geological interpretation; unobserved machine and operational confounding remain',
                             'Transformation adds no new measurements; may alter inductive bias',
                             'Auxiliary response surfaces add learned complexity beyond matched neural parameter counts',
                             'Crossfit training and full-fit heldout transformations differ; matched wrong deviations may be out of distribution',
                             'Correct versus wrong feature replacement is a predictive diagnostic, not geological causality'])
    (DEST/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    raw,mf,ids,transformed=prepare();base=json.loads(paths[1].read_text(encoding='utf-8'));ym=np.array(base['label_log_mean']);ys=np.array(base['label_log_std'])
    metrics=[];predictions=[];runs=[]
    for kind in KINDS:
        a={k:torch.tensor(raw[k],dtype=torch.float32) for k in ['history','y']};a['source']=torch.tensor(transformed[kind],dtype=torch.float32)
        def take(ix):return {k:v[ix] for k,v in a.items()}
        for seed in SEEDS:
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);model=make_model('source_attention_matched')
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
            model.load_state_dict(saved);model.eval();torch.save(dict(state_dict=saved,kind=kind,seed=seed),DEST/'models'/f'{kind}_{seed}.pt');pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];pred=np.maximum(0,np.expm1(np.clip(model(take(ix)).numpy()*ys+ym,-20,20)));truth=np.expm1(raw['y'][ix]*ys+ym)
                    for j,target in enumerate(['F','T']):
                        e=pred[:,j]-truth[:,j];baseline=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean();metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-np.abs(e).mean()/baseline)))
                    for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
            model.zero_grad();model(take(ids['train'][:2])).sum().backward();count=sum(p.numel() for p in model.parameters() if p.grad is not None);assert count==7145
            runs.append(dict(model=kind,seed=seed,epochs=len(log),parameters_with_gradient=count));pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,'epochs',len(log),'elapsed',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(metrics);s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for ref in ['raw_source','state_only','matched_wrong_deviation']:
                gain=100*(1-t.conditional_deviation.mean()/t[ref].mean());wins=int(t.conditional_deviation.lt(t[ref]).sum());comparisons.append(dict(split=split,target=target,reference=ref,improvement_percent=gain,winning_seeds=wins,passes=bool(gain>0 and wins>=3)))
    c=pd.DataFrame(comparisons);c.to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_neural_trained_runs=20,source_response_surfaces=8,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True,conditional_information_criterion_passed=bool(c[c.target.eq('T')].passes.all())),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(c.to_string(index=False),flush=True)


if __name__=='__main__':main()
