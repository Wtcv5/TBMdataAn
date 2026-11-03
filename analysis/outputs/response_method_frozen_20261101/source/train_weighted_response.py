"""Full-source conditional response weighting with fixed nonlinear response models."""
import copy
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from prepare_conditional_source import DEST as CONDITIONAL, MARGINAL, BASE, OUT
from train_response_transfer import ResponseModel, fit, seed_all, SEEDS
from train_source_relevance import decode

DEST=OUT/'weighted_response_v1'


def weights(score):
    a=np.exp(np.asarray(score,dtype=np.float64)-np.max(score))
    return (a/a.mean()).astype(np.float32)


def fit_weighted(model,x,y,w,vx,vy):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loss=nn.SmoothL1Loss(reduction='none');best=float('inf');saved=None;stale=0;logs=[];bestepoch=0
    for epoch in range(1,61):
        model.train();total=0
        for ix in np.array_split(np.random.permutation(len(x)),np.arange(128,len(x),128)):
            objective=(loss(model(x[ix]),y[ix])*w[ix]).mean()
            optimizer.zero_grad();objective.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            total+=float(objective.detach())*len(ix)
        model.eval()
        with torch.no_grad():vl=float(loss(model(vx),vy).mean())
        logs.append(dict(epoch=epoch,train_loss=total/len(x),validation_loss=vl))
        if vl<best-1e-6:best=vl;saved=copy.deepcopy(model.state_dict());bestepoch=epoch;stale=0
        else:stale+=1
        if stale>=10:break
    model.load_state_dict(saved)
    return model,logs,bestepoch


def main():
    torch.set_num_threads(2);started=time.perf_counter();DEST.mkdir(exist_ok=True)
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    paths=[BASE/'dataset.npz',BASE/'data_config.json',MARGINAL/'selection.npz',CONDITIONAL/'selection.npz',CONDITIONAL/'metrics.csv',CONDITIONAL/'predictions.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(input_hashes=hashes,source_windows=5000,target_training_labels=100,target_validation_labels=1000,
        mechanism='Source SmoothL1 per-example loss multiplied by exp(domain score), globally normalized to mean1; no clipping, temperature, prediction mixing or target heldout score fitting.',
        rationale='Conditional score approximates log target/source conditional-response density ratio under ideal balanced domain classifiers. Conditional-only weighting preserves source-history coverage; does not exactly estimate target joint risk.',
        controls='Uniform full-source5000 reused; marginal-input density-ratio weights; permuted-target-response conditional weights; prior hard conditional1000 reused.',
        optimization='Same 5000 examples each epoch, same shuffled minibatches, max60epochs/patience10/source validation, same target fit as prior experiments. Early stopping can yield different total updates.',
        caveat='Development evaluation has been examined repeatedly; estimated ratios can be poorly calibrated. Target100training labels used by conditional selector and normalization.')
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    raw=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());c=np.load(CONDITIONAL/'selection.npz');m=np.load(MARGINAL/'selection.npz')
    scores={'conditional_weight':c['conditional_score'],'marginal_weight':m['relevance'],'permuted_response_weight':c['permuted_target_response_score']}
    arrays={kind:weights(score) for kind,score in scores.items()};np.savez_compressed(DEST/'weights.npz',**arrays)
    diagnostics=[]
    for kind,w in arrays.items():
        assert np.isfinite(w).all() and (w>0).all() and np.isclose(w.mean(),1)
        diagnostics.append(dict(model=kind,n=len(w),minimum=float(w.min()),maximum=float(w.max()),effective_sample_size=float(w.sum()**2/(w*w).sum())))
    pd.DataFrame(diagnostics).to_csv(DEST/'weight_diagnostics.csv',index=False)
    oldm=pd.read_csv(CONDITIONAL/'metrics.csv');oldp=pd.read_csv(CONDITIONAL/'predictions.csv');keep=['full_source','conditional_source']
    metrics=oldm[oldm.model.isin(keep)].to_dict('records');predictions=oldp[oldp.model.isin(keep)].to_dict('records');runs=[]
    sx=torch.tensor(raw['source_train_x']);sy=torch.tensor(raw['source_train_y']);svx=torch.tensor(raw['source_validation_x']);svy=torch.tensor(raw['source_validation_y'])
    tx=torch.tensor(raw['target_train_x']);ty=torch.tensor(raw['target_train_y']);vx=torch.tensor(raw['target_validation_x']);vy=torch.tensor(raw['target_validation_y'])
    for kind,w in arrays.items():
        for seed in SEEDS:
            seed_all(seed);model=ResponseModel();model,log,best=fit_weighted(model,sx,sy,torch.tensor(w),svx,svy)
            pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_source_{seed}.csv',index=False);epochs=len(log)
            for stage in ['source_only','target_adapted']:
                if stage=='target_adapted':
                    seed_all(seed);ResponseModel();model,log,best,_=fit(model,tx,ty,vx,vy,100,15,.0005,16,True)
                    pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_target_{seed}.csv',index=False)
                torch.save(dict(state_dict=model.state_dict(),model=kind,stage=stage,seed=seed),DEST/'models'/f'{kind}_{stage}_{seed}.pt')
                runs.append(dict(model=kind,stage=stage,seed=seed,epochs=epochs if stage=='source_only' else len(log),best_epoch=best))
                for split in ['validation','evaluation']:
                    pred=decode(model,raw,cfg,split);truth=raw['target_'+split+'_truth'];persist=np.expm1(raw['target_'+split+'_current_log_T']);e=pred-truth
                    metrics.append(dict(model=kind,stage=stage,seed=seed,split=split,n=len(pred),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-abs(e).mean()/abs(persist-truth).mean())))
                    for i in range(len(pred)):predictions.append(dict(model=kind,stage=stage,seed=seed,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i]),persistence=float(persist[i])))
            print(kind,seed,'seconds',round(time.perf_counter()-started,1),flush=True)
    metrics=pd.DataFrame(metrics);metrics.to_csv(DEST/'metrics.csv',index=False);pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    summary=metrics.groupby(['model','stage','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std')).reset_index();summary.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for (stage,split),g in metrics.groupby(['stage','split']):
        t=g.pivot(index='seed',columns='model',values='MAE')
        for ref in ['full_source','conditional_source','marginal_weight','permuted_response_weight']:
            comparisons.append(dict(stage=stage,split=split,reference=ref,improvement_percent=100*(1-t.conditional_weight.mean()/t[ref].mean()),winning_seeds=int(t.conditional_weight.lt(t[ref]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_source_fits=15,new_target_fits=15,reused_checkpoints=20,elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
