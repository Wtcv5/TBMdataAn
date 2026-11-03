"""Test response-aware source selection without changing the response network."""
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from prepare_conditional_source import DEST, MARGINAL, BASE, OUT
from train_response_transfer import ResponseModel, fit, seed_all, SEEDS
from train_source_relevance import decode


def main():
    torch.set_num_threads(2);start=time.perf_counter()
    for n in ['models','logs']:(DEST/n).mkdir(exist_ok=True)
    raw=dict(np.load(BASE/'dataset.npz'));selection=np.load(DEST/'selection.npz');cfg=json.loads((BASE/'data_config.json').read_text())
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',MARGINAL/'predictions.csv',MARGINAL/'metrics.csv',DEST/'selection.npz',DEST/'selection_protocol.json']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(input_hashes=hashes,primary='conditional_source vs marginal relevant_source at same1000source windows and100target labels',
        mechanism='Correct estimated conditional-response compatibility, not input similarity alone',
        controls='Full5000source; random1000; marginally related1000; within-day shuffled marginal relevance1000; target-response permutation1000',
        network='Unchanged GRU24+MLP3209parameters, same source/target optimizers and stopping rules',
        caveat='Exploratory replay with previously examined target evaluation; report all controls, do not select by evaluation')
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    # Preserve all prior controls and checkpoint predictions in this comparison.
    metrics=pd.read_csv(MARGINAL/'metrics.csv').to_dict('records');predictions=pd.read_csv(MARGINAL/'predictions.csv').to_dict('records');runs=[]
    for kind,key in [('conditional_source','conditional_indices'),('permuted_target_response','permuted_target_response_indices')]:
        ix=selection[key];sx=torch.tensor(raw['source_train_x'][ix]);sy=torch.tensor(raw['source_train_y'][ix]);svx=torch.tensor(raw['source_validation_x']);svy=torch.tensor(raw['source_validation_y'])
        tx=torch.tensor(raw['target_train_x']);ty=torch.tensor(raw['target_train_y']);vx=torch.tensor(raw['target_validation_x']);vy=torch.tensor(raw['target_validation_y'])
        for seed in SEEDS:
            seed_all(seed);model=ResponseModel();model,log,best,_=fit(model,sx,sy,svx,svy,60,10,.001,128,False)
            pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_source_{seed}.csv',index=False);source_epochs=len(log)
            for stage in ['source_only','target_adapted']:
                if stage=='target_adapted':
                    seed_all(seed);ResponseModel();model,log,best,_=fit(model,tx,ty,vx,vy,100,15,.0005,16,True)
                    pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_target_{seed}.csv',index=False)
                torch.save(dict(state_dict=model.state_dict(),model=kind,stage=stage,seed=seed),DEST/'models'/f'{kind}_{stage}_{seed}.pt')
                runs.append(dict(model=kind,stage=stage,seed=seed,epochs=source_epochs if stage=='source_only' else len(log),best_epoch=best))
                for split in ['validation','evaluation']:
                    group='target_'+split;pred=decode(model,raw,cfg,split);truth=raw[group+'_truth'];persist=np.expm1(raw[group+'_current_log_T']);e=pred-truth
                    metrics.append(dict(model=kind,stage=stage,seed=seed,split=split,n=len(pred),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-abs(e).mean()/abs(persist-truth).mean())))
                    for i in range(len(pred)):predictions.append(dict(model=kind,stage=stage,seed=seed,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i]),persistence=float(persist[i])))
            print(kind,seed,'source_epochs',source_epochs,'target_epochs',len(log),'elapsed',round(time.perf_counter()-start,1),flush=True)
    m=pd.DataFrame(metrics);m.to_csv(DEST/'metrics.csv',index=False);pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    s=m.groupby(['model','stage','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for (stage,split),g in m.groupby(['stage','split']):
        t=g.pivot(index='seed',columns='model',values='MAE')
        for ref in ['full_source','relevant_source','random_source','shuffled_relevance','permuted_target_response']:
            comparisons.append(dict(stage=stage,split=split,reference=ref,improvement_percent=100*(1-t.conditional_source.mean()/t[ref].mean()),winning_seeds=int(t.conditional_source.lt(t[ref]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_source_fits=10,new_target_fits=10,auxiliary_selector_fits=6,reused_response_checkpoints=40,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
