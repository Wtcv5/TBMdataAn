"""Fit ordinary section-load models under a fixed engineering task protocol."""
import copy
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from audit_twin_value import new_model, features
from prepare_engineering_transfer import DEST, OUT

KINDS=['self_mlp','self_attention','twin_attention']
SEEDS=[42,43,44,45,46]


def main():
    torch.set_num_threads(2);start=time.perf_counter()
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    paths=[DEST/'dataset.npz',DEST/'query_manifest.csv',DEST/'data_config.json']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    raw=dict(np.load(paths[0]));mf=pd.read_csv(paths[1]);cfg=json.loads(paths[2].read_text());ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    ids={s:np.flatnonzero(mf.split.eq(s)) for s in ['train','validation','evaluation']}
    assert {s:len(ix) for s,ix in ids.items()}==dict(train=108,validation=31,evaluation=37)
    protocol=dict(primary_model='twin_attention',primary_target='T',primary_metric='MAE',primary_reference='self_attention',
                  seeds=SEEDS,variants=KINDS,input_hashes=hashes,split_counts={s:len(ix) for s,ix in ids.items()},
                  training='Same AdamW .002/.001, joint standardized logF/T SmoothL1, batch<=16, max150,validation patience20',
                  use='At running candidate5m-cell entry, section mean operating-load trend reference, not peak or instantaneous safety control',
                  evidence='Assess primary torque benefit in specified developmental engineering setting; report seed repeatability and all regressions; no all-target/all-condition victory requirement',
                  checkpoint_for_replay='Within preselected twin architecture, choose seed by validation torque MAE only; no evaluation selection',
                  subgroup_policy='Report expanded evaluation, old32evaluation bins and new5evaluation bins separately; new bins are correlated developmental data, not independent validation',
                  limitations=['No proposed new neural enhancement module','Candidate spatial mapping and raw export units','Future label qualification is offline evaluation-only','Prediction accuracy does not establish field benefit or alarm reliability'])
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    metrics=[];predictions=[];runs=[]
    for kind in KINDS:
        a=features(raw,kind,np.zeros(len(mf),dtype=int))
        def take(ix):return {k:v[ix] for k,v in a.items()}
        for seed in SEEDS:
            torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);model=new_model(kind)
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001);loss=nn.SmoothL1Loss();best=float('inf');saved=None;stale=0;log=[];bestepoch=0
            for epoch in range(1,151):
                model.train();total=0
                for ix in np.array_split(np.random.permutation(ids['train']),7):
                    b=take(ix);l=loss(model(b),b['y']);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();total+=l.item()*len(ix)
                model.eval()
                with torch.no_grad():vl=loss(model(take(ids['validation'])),a['y'][ids['validation']]).item()
                log.append(dict(epoch=epoch,train_loss=total/len(ids['train']),validation_loss=vl))
                if vl<best-1e-5:best=vl;saved=copy.deepcopy(model.state_dict());stale=0;bestepoch=epoch
                else:stale+=1
                if stale>=20:break
            model.load_state_dict(saved);model.eval();torch.save(dict(state_dict=saved,kind=kind,seed=seed),DEST/'models'/f'{kind}_{seed}.pt')
            pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            with torch.no_grad():
                for split in ['validation','evaluation']:
                    ix=ids[split];pred=np.maximum(0,np.expm1(np.clip(model(take(ix)).numpy()*ys+ym,-20,20)));truth=np.expm1(raw['y'][ix]*ys+ym)
                    for j,target in enumerate(['F','T']):
                        e=pred[:,j]-truth[:,j];base=np.abs(raw['persistence'][ix,j]-truth[:,j]).mean();metrics.append(dict(model=kind,seed=seed,split=split,target=target,n=len(ix),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-np.abs(e).mean()/base)))
                    for j,i in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,query_index=int(i),bin_id=int(mf.bin_id.iloc[i]),previously_evaluated_bin=bool(mf.previously_evaluated_bin.iloc[i]),F_true=truth[j,0],T_true=truth[j,1],F_pred=pred[j,0],T_pred=pred[j,1]))
            model.zero_grad();model(take(ids['train'][:2])).sum().backward();count=sum(p.numel() for p in model.parameters() if p.grad is not None);assert abs(count-7145)<=10
            runs.append(dict(model=kind,seed=seed,epochs=len(log),best_epoch=bestepoch,parameters_with_gradient=count));pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,'epochs',len(log),'elapsed',round(time.perf_counter()-start,1),flush=True)
    p=pd.DataFrame(predictions);m=pd.DataFrame(metrics)
    p.to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    s=m.groupby(['model','split','target']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();s.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for ref in ['self_mlp','self_attention']:
                comparisons.append(dict(split=split,target=target,reference=ref,improvement_percent=100*(1-t.twin_attention.mean()/t[ref].mean()),winning_seeds=int(t.twin_attention.lt(t[ref]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    subgroups=[]
    for old,group in p[p.split.eq('evaluation')].groupby('previously_evaluated_bin'):
        for (kind,seed),g in group.groupby(['model','seed']):
            for target in ['F','T']:subgroups.append(dict(previously_evaluated_bin=old,model=kind,seed=seed,target=target,n=len(g),MAE=float((g[target+'_pred']-g[target+'_true']).abs().mean())))
    pd.DataFrame(subgroups).to_csv(DEST/'evaluation_subgroups.csv',index=False)
    selection=m[m.model.eq('twin_attention')&m.split.eq('validation')&m.target.eq('T')].sort_values(['MAE','seed']).iloc[0];chosen=int(selection.seed)
    selection_config=dict(model='twin_attention',seed=chosen,selected_by='minimum validation torque MAE; ties lower seed',validation_T_MAE=float(selection.MAE),checkpoint=f'models/twin_attention_{chosen}.pt')
    (DEST/'replay_model.json').write_text(json.dumps(selection_config,indent=2),encoding='utf-8')
    replay=p[p.model.eq('twin_attention')&p.seed.eq(chosen)].merge(mf.reset_index(names='query_index')[['query_index','query_time','source_maturity','label_maturity','source_age_days']],on='query_index',validate='one_to_one')
    replay['F_persistence']=raw['persistence'][replay.query_index,0];replay['T_persistence']=raw['persistence'][replay.query_index,1]
    replay.to_csv(DEST/'section_load_replay.csv',index=False)
    assert all(hashlib.sha256((OUT/path).read_bytes()).hexdigest()==h for path,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_trained_runs=15,elapsed_seconds=time.perf_counter()-start,input_hashes_unchanged=True,replay_seed=chosen),indent=2),encoding='utf-8')
    print(s.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False));print('REPLAY',selection_config,flush=True)


if __name__=='__main__':main()
