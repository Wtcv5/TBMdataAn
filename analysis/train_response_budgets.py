"""Matched learning curves for target-only, full adaptation and head adaptation."""
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from prepare_response_budgets import DEST, BASE, OUT, BUDGETS
from train_response_transfer import ResponseModel, fit, seed_all, SEEDS

KINDS=['target_only','full_finetune','head_only','source_no_update']


def main():
    torch.set_num_threads(2);started=time.perf_counter()
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    raw=dict(np.load(DEST/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    paths=[DEST/'dataset.npz',DEST/'training_manifest.csv',DEST/'data_config.json',BASE/'data_config.json']
    paths += [BASE/'models'/f'{prefix}_{seed}.pt' for seed in SEEDS for prefix in ['pretrain_full','target_only_full','transfer_full']]
    paths += [OUT/'response_adapter_v1/models'/f'head_only_{seed}.pt' for seed in SEEDS]
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(budgets=BUDGETS,seeds=SEEDS,variants=KINDS,input_hashes=hashes,
        architecture='Identical7input GRU24 and MLP24/32/1,3209parameters; head-only trains833',
        training='Original target adaptation procedure: AdamW .0005/.0001,batch16,clip1,max100epochs,patience15,initial epoch0 eligible',
        controls='No changes to source weights,100sample scalers,heldout windows,loss,optimizer or task',
        question='How does target sample budget change adaptation and transfer value?',
        temporal_analysis='Report fixed calendar months separately; do not choose per-month models from future errors',
        deployment_selection='For each budget, choose among methods/seeds only by target validation MAE; evaluate resulting chosen model without evaluation-based selection',
        caveats=['1000additional target validation labels for every budget','source_no_update still uses100label common scaling','Explored developmental data, not an untouched final evaluation','Nested samples span same57days and do not establish chronological cold-start learning'])
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    records=[];predictions=[];runs=[]
    vx=torch.tensor(raw['target_validation_x'],dtype=torch.float32);vy=torch.tensor(raw['target_validation_y'],dtype=torch.float32)
    for budget in BUDGETS:
        tx=torch.tensor(raw[f'x_{budget}'],dtype=torch.float32);ty=torch.tensor(raw[f'y_{budget}'],dtype=torch.float32)
        for kind in KINDS:
            for seed in SEEDS:
                seed_all(seed);model=ResponseModel()
                if kind!='target_only':model.load_state_dict(torch.load(BASE/'models'/f'pretrain_full_{seed}.pt',weights_only=True)['state_dict'])
                if kind=='head_only':
                    for param in model.gru.parameters():param.requires_grad_(False)
                if kind=='source_no_update':
                    for param in model.parameters():param.requires_grad_(False)
                    origin='reused_source';epochs=0;bestepoch=0
                elif budget==100:
                    if kind=='head_only':
                        state=torch.load(OUT/'response_adapter_v1/models'/f'head_only_{seed}.pt',weights_only=True)['state_dict'];state={k.removeprefix('base.'):v for k,v in state.items()}
                    else:
                        prefix='target_only_full' if kind=='target_only' else 'transfer_full';state=torch.load(BASE/'models'/f'{prefix}_{seed}.pt',weights_only=True)['state_dict']
                    model.load_state_dict(state);origin='reused_budget100';epochs=0;bestepoch=0
                else:
                    model,log,bestepoch,initial=fit(model,tx,ty,vx,vy,100,15,.0005,16,True);origin='trained';epochs=len(log)
                    pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{budget}_{seed}.csv',index=False)
                model.eval();torch.save(dict(state_dict=model.state_dict(),kind=kind,budget=budget,seed=seed),DEST/'models'/f'{kind}_{budget}_{seed}.pt')
                for split in ['validation','evaluation']:
                    group='target_'+split;x=torch.tensor(raw[group+'_x'],dtype=torch.float32)
                    with torch.no_grad():z=np.concatenate([model(x[j:j+512]).numpy() for j in range(0,len(x),512)])
                    pred=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)));truth=raw[group+'_truth'];persistence=np.expm1(raw[group+'_current_log_T']);e=pred-truth
                    records.append(dict(budget=budget,model=kind,seed=seed,split=split,n=len(pred),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-abs(e).mean()/abs(persistence-truth).mean())))
                    for i in range(len(pred)):predictions.append(dict(budget=budget,model=kind,seed=seed,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i]),persistence=float(persistence[i])))
                if kind in ['head_only','source_no_update']:
                    source=torch.load(BASE/'models'/f'pretrain_full_{seed}.pt',weights_only=True)['state_dict']
                    for k,v in model.state_dict().items():
                        if kind=='source_no_update' or k.startswith('gru.'):assert torch.equal(v,source[k])
                runs.append(dict(budget=budget,model=kind,seed=seed,origin=origin,epochs=epochs,best_epoch=bestepoch,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
                pd.DataFrame(records).to_csv(DEST/'metrics.csv',index=False)
                print(budget,kind,seed,origin,'epochs',epochs,'elapsed',round(time.perf_counter()-started,1),flush=True)
    m=pd.DataFrame(records);p=pd.DataFrame(predictions);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False);p.to_csv(DEST/'predictions.csv',index=False)
    summary=m.groupby(['budget','model','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();summary.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for (budget,split),g in m.groupby(['budget','split']):
        t=g.pivot(index='seed',columns='model',values='MAE')
        for candidate,reference in [('full_finetune','target_only'),('head_only','target_only'),('full_finetune','source_no_update'),('head_only','source_no_update')]:
            comparisons.append(dict(budget=budget,split=split,model=candidate,reference=reference,improvement_percent=100*(1-t[candidate].mean()/t[reference].mean()),winning_seeds=int(t[candidate].lt(t[reference]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    metadata=pd.read_csv(BASE/'manifest.csv');selected=[];monthly=[]
    for budget,g in m[m.split.eq('validation')].groupby('budget'):
        winner=g.sort_values(['MAE','model','seed']).iloc[0];result=m[m.budget.eq(budget)&m.model.eq(winner.model)&m.seed.eq(winner.seed)&m.split.eq('evaluation')].iloc[0]
        selected.append(dict(budget=int(budget),model=winner.model,seed=int(winner.seed),validation_MAE=float(winner.MAE),evaluation_MAE=float(result.MAE)))
    pd.DataFrame(selected).to_csv(DEST/'validation_selected_models.csv',index=False)
    for split in ['validation','evaluation']:
        dates=metadata[metadata.group.eq('target_'+split)].set_index('array_row').query_time.str[:7]
        for (budget,kind,seed),g in p[p.split.eq(split)].groupby(['budget','model','seed']):
            g=g.copy();g['month']=g.array_row.map(dates)
            for month,z in g.groupby('month'):monthly.append(dict(budget=budget,model=kind,seed=seed,split=split,month=month,n=len(z),MAE=float((z.prediction-z.truth).abs().mean())))
    pd.DataFrame(monthly).to_csv(DEST/'monthly_metrics.csv',index=False)
    assert all(hashlib.sha256((OUT/path).read_bytes()).hexdigest()==h for path,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_target_fits=30,unique_reused_checkpoints=20,reused_checkpoint_evaluations=30,elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False));print(pd.DataFrame(selected).to_string(index=False),flush=True)


if __name__=='__main__':main()
