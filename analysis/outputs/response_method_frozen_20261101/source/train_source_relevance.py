"""Matched-source-budget relevance selection for nonlinear response transfer."""
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from prepare_source_relevance import DEST, BASE, OUT
from train_response_transfer import ResponseModel, fit, seed_all, SEEDS

KINDS=['full_source','relevant_source','random_source','shuffled_relevance']


def decode(model,raw,cfg,split):
    group='target_'+split;x=torch.tensor(raw[group+'_x'],dtype=torch.float32);model.eval()
    with torch.no_grad():z=np.concatenate([model(x[j:j+512]).numpy() for j in range(0,len(x),512)])
    return np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))


def main():
    started=time.perf_counter();torch.set_num_threads(2)
    for n in ['models','logs']:(DEST/n).mkdir(exist_ok=True)
    raw=dict(np.load(BASE/'dataset.npz'));choice=dict(np.load(DEST/'selection.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',DEST/'selection.npz',DEST/'selection_protocol.json',DEST/'selected_source_manifest.csv']
    paths += [BASE/'models'/f'{prefix}_{seed}.pt' for seed in SEEDS for prefix in ['pretrain_full','transfer_full']]
    paths += list((DEST/'selector_models').glob('fold_*.pt'))
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(variants=KINDS,seeds=SEEDS,input_hashes=hashes,
        hypothesis='A nonlinear operating-history relevance learner can preferentially transfer source responses supported by target training states',
        source_budget='Relevant/random/shuffled1000windows with identical day quotas; original full-source5000 as strong reference',
        target_budget='Same100training,1000validation,3000evaluation windows; original fixed normalization',
        fitting='Identical GRU24+MLP, source60epochs/patience10/AdamW.001 batch128; target100epochs/patience15/AdamW.0005 batch16; epoch0 target eligible',
        primary='Relevant vs random at same source amount and compute; compare original5000source baseline and within-day shuffled scores',
        limitations=['Input relevance is not conditional-response invariance','Full source has more source data and optimization steps per epoch',
                     'One fixed selection and permutation; optimizer seeds do not vary the selector','Explored one-pair replay; no new independent test',
                     'Selection1000 is a fixed source training budget, not a prediction mixture coefficient'])
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    target_x=torch.tensor(raw['target_train_x'],dtype=torch.float32);target_y=torch.tensor(raw['target_train_y'],dtype=torch.float32)
    vx=torch.tensor(raw['target_validation_x'],dtype=torch.float32);vy=torch.tensor(raw['target_validation_y'],dtype=torch.float32)
    svx=torch.tensor(raw['source_validation_x'],dtype=torch.float32);svy=torch.tensor(raw['source_validation_y'],dtype=torch.float32)
    records=[];predictions=[];runs=[]
    def record(model,kind,stage,seed):
        for split in ['validation','evaluation']:
            group='target_'+split;pred=decode(model,raw,cfg,split);truth=raw[group+'_truth'];persist=np.expm1(raw[group+'_current_log_T']);err=pred-truth
            records.append(dict(model=kind,stage=stage,seed=seed,split=split,n=len(pred),MAE=float(abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),skill_percent=100*(1-abs(err).mean()/abs(persist-truth).mean())))
            for i in range(len(pred)):predictions.append(dict(model=kind,stage=stage,seed=seed,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i]),persistence=float(persist[i])))
    for kind in KINDS:
        for seed in SEEDS:
            seed_all(seed);model=ResponseModel()
            if kind=='full_source':
                model.load_state_dict(torch.load(BASE/'models'/f'pretrain_full_{seed}.pt',weights_only=True)['state_dict']);source_epochs=0;source_best=0;origin='reused'
            else:
                selected=choice[{'relevant_source':'relevant','random_source':'random','shuffled_relevance':'shuffled'}[kind]]
                sx=torch.tensor(raw['source_train_x'][selected],dtype=torch.float32);sy=torch.tensor(raw['source_train_y'][selected],dtype=torch.float32)
                model,log,source_best,_=fit(model,sx,sy,svx,svy,60,10,.001,128,False);source_epochs=len(log);origin='trained'
                pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_source_{seed}.csv',index=False)
            torch.save(dict(state_dict=model.state_dict(),model=kind,seed=seed,stage='source_only'),DEST/'models'/f'{kind}_source_only_{seed}.pt');record(model,kind,'source_only',seed)
            runs.append(dict(model=kind,stage='source_only',seed=seed,origin=origin,epochs=source_epochs,best_epoch=source_best,labels=5000 if kind=='full_source' else 1000))
            if kind=='full_source':
                model.load_state_dict(torch.load(BASE/'models'/f'transfer_full_{seed}.pt',weights_only=True)['state_dict']);target_epochs=0;target_best=0
            else:
                # Reset target-stage RNG to match the original transfer protocol.
                seed_all(seed)
                # Original protocol constructs a fresh network before loading
                # pretrained weights, consuming this fixed initialization RNG.
                ResponseModel()
                model,log,target_best,_=fit(model,target_x,target_y,vx,vy,100,15,.0005,16,True);target_epochs=len(log)
                pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_target_{seed}.csv',index=False)
            torch.save(dict(state_dict=model.state_dict(),model=kind,seed=seed,stage='target_adapted'),DEST/'models'/f'{kind}_target_adapted_{seed}.pt');record(model,kind,'target_adapted',seed)
            runs.append(dict(model=kind,stage='target_adapted',seed=seed,origin=origin,epochs=target_epochs,best_epoch=target_best,labels=100))
            pd.DataFrame(records).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,origin,'source_epochs',source_epochs,'target_epochs',target_epochs,'elapsed',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(records);s=m.groupby(['model','stage','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for (stage,split),g in m.groupby(['stage','split']):
        t=g.pivot(index='seed',columns='model',values='MAE')
        for ref in ['full_source','random_source','shuffled_relevance']:
            comparisons.append(dict(stage=stage,split=split,reference=ref,improvement_percent=100*(1-t.relevant_source.mean()/t[ref].mean()),winning_seeds=int(t.relevant_source.lt(t[ref]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_source_fits=15,new_target_fits=15,auxiliary_selector_fits=3,reused_checkpoints=10,elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
