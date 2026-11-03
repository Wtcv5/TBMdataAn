"""Preserve pretrained response dynamics and adapt latent state discrepancies."""
import copy
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from prepare_response_transfer import DEST as SOURCE
from train_response_transfer import ResponseModel, seed_all

DEST=SOURCE.parent/'response_adapter_v1'
SEEDS=[42,43,44,45,46]
KINDS=['source_zero_shot','full_finetune','head_only','generic_adapter','tracking_adapter','stale_tracking_adapter']


def tracking(x,cfg):
    # Differences are formed in original log coordinates, not between channels
    # with different standardization scales. This is a numerical state feature,
    # not a claimed identified actuator law.
    original=x[:,:,:6]*np.array(cfg['input_std'])+np.array(cfg['input_mean'])
    error=original[:,:,[4,5]]-original[:,:,[2,3]]
    span=np.maximum(x[:,-1,6]-x[:,0,6],1e-6)
    return np.concatenate([error[:,-1],error.mean(1),(error[:,-1]-error[:,0])/span[:,None]],axis=1).astype(np.float32)


class Adapter(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.base=ResponseModel()
        for p in self.base.parameters():p.requires_grad_(kind=='full_finetune')
        if kind=='head_only':
            for p in self.base.head.parameters():p.requires_grad_(True)
        if kind in ['generic_adapter','tracking_adapter','stale_tracking_adapter']:
            rank=5 if kind=='generic_adapter' else 4;inputs=24 if kind=='generic_adapter' else 30
            self.down=nn.Linear(inputs,rank);self.up=nn.Linear(rank,24)
            nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,x,context):
        if self.kind in ['source_zero_shot','full_finetune','head_only']:return self.base(x)
        h=self.base.gru(x)[1][-1]
        condition=h if self.kind=='generic_adapter' else torch.cat([h,context],-1)
        adapted=h+self.up(torch.nn.functional.gelu(self.down(condition)))
        return self.base.head(adapted).squeeze(-1)


def prepare_context(raw,cfg):
    contexts={g:tracking(raw[g+'_x'],cfg) for g in ['target_train','target_validation','target_evaluation']}
    mean=contexts['target_train'].mean(0);std=np.maximum(contexts['target_train'].std(0),.05)
    contexts={g:(v-mean)/std for g,v in contexts.items()}
    donors={};states=raw['target_train_x'][:,-1,:4]
    for group in contexts:
        distances=((raw[group+'_x'][:,-1,None,:4]-states[None])**2).sum(-1)
        if group=='target_train':np.fill_diagonal(distances,np.inf)
        donors[group]=distances.argmin(1)
    np.savez_compressed(DEST/'context_dataset.npz',**{g+'_context':v for g,v in contexts.items()},**{g+'_donor':v for g,v in donors.items()})
    (DEST/'context_config.json').write_text(json.dumps(dict(mean=mean.tolist(),std=std.tolist(),
        definition='Current and mean log(setpoint)-log(measurement) for n/v, plus first-last change divided by observed history span in minutes; six features',
        donor='Nearest last observed normalized F/T/n/v among100target training windows; exclude same example for training; all stale heldout contexts predate heldout queries',
        caveat='Numerical tracking-state discrepancy, candidate units/semantics; no causal actuator or geology identification'),indent=2),encoding='utf-8')
    return contexts,donors


def main():
    torch.set_num_threads(2);started=time.perf_counter();DEST.mkdir(exist_ok=True)
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    raw=dict(np.load(SOURCE/'dataset.npz'));cfg=json.loads((SOURCE/'data_config.json').read_text());contexts,donors=prepare_context(raw,cfg)
    paths=[SOURCE/'dataset.npz',SOURCE/'data_config.json',SOURCE/'manifest.csv',DEST/'context_dataset.npz',DEST/'context_config.json']
    paths += [SOURCE/'models'/f'{name}_{seed}.pt' for seed in SEEDS for name in ['pretrain_full','transfer_full']]
    hashes={str(p.relative_to(SOURCE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(variants=KINDS,seeds=SEEDS,input_hashes=hashes,target_training_labels=100,target_validation_labels=1000,
        problem='Ordinary100sample fine tuning slightly changes source dynamics yet can worsen future-period prediction; retain shared response and adapt conditional state',
        mechanism='Freeze source GRU and source head; learned rank4 nonlinear latent-state adapter conditioned on current/past setpoint-measurement discrepancies; starts as identity',
        controls='Source zero shot; ordinary full fine tune; head-only; unconditioned rank5 adapter (more trainable parameters); stale training-context rank4 adapter',
        primary='tracking_adapter vs ordinary full_finetune raw20s torque MAE; report zero-shot and adaptation controls, no all-conditions victory requirement',
        mechanism_evidence='Current discrepancy conditioning needs gains over generic and stale-context controls; beating fine tuning alone does not prove this condition is needed',
        training='Same fixed100/1000/3000 data,100epochs max,patience15,AdamW .0005/.0001,batch16,clip1;epoch0 eligible; no prediction-level manual coefficients',
        limitations=['Same explored response replay','Bottleneck adapter and state conditioning are established forms, no novelty proven by naming',
                     'Generic269 vs conditional244 trainable parameters; no exact functional-capacity equality','Pretrained dynamics may already be adequate without adaptation'])
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    tensors={g:torch.tensor(raw[g+'_x'],dtype=torch.float32) for g in contexts};ys={g:torch.tensor(raw[g+'_y'],dtype=torch.float32) for g in ['target_train','target_validation']}
    records=[];predictions=[];runs=[]
    for kind in KINDS:
        con={g:torch.tensor(contexts['target_train'][donors[g]] if kind=='stale_tracking_adapter' else contexts[g],dtype=torch.float32) for g in contexts}
        for seed in SEEDS:
            seed_all(seed);model=Adapter(kind)
            pre=torch.load(SOURCE/'models'/f'pretrain_full_{seed}.pt',weights_only=True)['state_dict']
            state=torch.load(SOURCE/'models'/f'transfer_full_{seed}.pt',weights_only=True)['state_dict'] if kind=='full_finetune' else pre
            model.base.load_state_dict(state);trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
            if kind in ['source_zero_shot','full_finetune']:epochs=0;bestepoch=0;origin='reused'
            else:
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0005,weight_decay=.0001);loss=nn.SmoothL1Loss();model.eval()
                with torch.no_grad():best=float(loss(model(tensors['target_validation'],con['target_validation']),ys['target_validation']))
                saved=copy.deepcopy(model.state_dict());stale=0;log=[];bestepoch=0
                for epoch in range(1,101):
                    model.train();order=np.random.permutation(100);total=0
                    for j in range(0,100,16):
                        ix=order[j:j+16];l=loss(model(tensors['target_train'][ix],con['target_train'][ix]),ys['target_train'][ix]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();total+=float(l.detach())*len(ix)
                    model.eval()
                    with torch.no_grad():vl=float(loss(model(tensors['target_validation'],con['target_validation']),ys['target_validation']))
                    log.append(dict(epoch=epoch,train_loss=total/100,validation_loss=vl))
                    if vl<best-1e-6:best=vl;saved=copy.deepcopy(model.state_dict());bestepoch=epoch;stale=0
                    else:stale+=1
                    if stale>=15:break
                model.load_state_dict(saved);epochs=len(log);origin='trained';pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            # Frozen source parameters must be bit-identical to their checkpoint.
            for key,value in model.base.state_dict().items():
                if kind not in ['full_finetune','head_only'] or (kind=='head_only' and key.startswith('gru.')):assert torch.equal(value,pre[key])
            model.eval();torch.save(dict(state_dict=model.state_dict(),kind=kind,seed=seed),DEST/'models'/f'{kind}_{seed}.pt')
            for split in ['validation','evaluation']:
                group='target_'+split;x=tensors[group];c=con[group]
                with torch.no_grad():z=np.concatenate([model(x[j:j+512],c[j:j+512]).numpy() for j in range(0,len(x),512)])
                pred=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)));truth=raw[group+'_truth'];persist=np.expm1(raw[group+'_current_log_T']);e=pred-truth
                records.append(dict(model=kind,seed=seed,split=split,n=len(pred),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-abs(e).mean()/abs(persist-truth).mean())))
                for i in range(len(pred)):predictions.append(dict(model=kind,seed=seed,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i]),persistence=float(persist[i])))
            runs.append(dict(model=kind,seed=seed,origin=origin,epochs=epochs,best_epoch=bestepoch,trainable_parameters=trainable,total_parameters=sum(p.numel() for p in model.parameters())))
            pd.DataFrame(records).to_csv(DEST/'metrics.csv',index=False)
            print(kind,seed,origin,'trainable',trainable,'epochs',epochs,'best',bestepoch,'elapsed',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(runs).to_csv(DEST/'runs.csv',index=False)
    m=pd.DataFrame(records);summary=m.groupby(['model','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();summary.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        t=m[m.split.eq(split)].pivot(index='seed',columns='model',values='MAE')
        for reference in ['full_finetune','source_zero_shot','head_only','generic_adapter','stale_tracking_adapter']:
            comparisons.append(dict(split=split,reference=reference,improvement_percent=100*(1-t.tracking_adapter.mean()/t[reference].mean()),winning_seeds=int(t.tracking_adapter.lt(t[reference]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((SOURCE.parent/path).read_bytes()).hexdigest()==h for path,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(new_target_fits=20,reused_checkpoints=10,elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
