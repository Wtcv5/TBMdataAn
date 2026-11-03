"""First fixed-budget nonlinear command-response transfer experiment."""
import copy
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from prepare_response_transfer import DEST, OUT

SEEDS=[42,43,44,45,46]
KINDS=['target_only_full','transfer_full','target_only_no_commands','transfer_no_commands','transfer_shuffled_commands']


class ResponseModel(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(7,24,batch_first=True);self.head=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x):return self.head(self.gru(x)[1][-1]).squeeze(-1)


def x_for(raw,group,mode):
    x=torch.tensor(raw[group+'_x'],dtype=torch.float32)
    if mode=='no_commands':x[:,:,4:6]=0
    elif mode=='shuffled_commands':x[:,:,4:6]=torch.tensor(raw[group+'_shuffled_commands'])
    return x


def fit(model,x,y,vx,vy,max_epochs,patience,lr,batch_size,allow_initial):
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001);loss=nn.SmoothL1Loss();model.eval()
    with torch.no_grad():initial=float(loss(model(vx),vy))
    best=initial if allow_initial else float('inf');saved=copy.deepcopy(model.state_dict()) if allow_initial else None;bestepoch=0;stale=0;log=[]
    for epoch in range(1,max_epochs+1):
        model.train();total=0
        order=np.random.permutation(len(x))
        for start in range(0,len(x),batch_size):
            ix=order[start:start+batch_size];l=loss(model(x[ix]),y[ix]);optimizer.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=float(l.detach())*len(ix)
        model.eval()
        with torch.no_grad():vl=float(loss(model(vx),vy))
        log.append(dict(epoch=epoch,train_loss=total/len(x),validation_loss=vl))
        if vl<best-1e-6:best=vl;saved=copy.deepcopy(model.state_dict());bestepoch=epoch;stale=0
        else:stale+=1
        if stale>=patience:break
    model.load_state_dict(saved);return model,log,bestepoch,initial


def seed_all(seed):torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)


def main():
    torch.set_num_threads(2);started=time.perf_counter()
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    raw=dict(np.load(DEST/'dataset.npz'));dc=json.loads((DEST/'data_config.json').read_text())
    paths=[DEST/'dataset.npz',DEST/'data_config.json',DEST/'manifest.csv',DEST/'history_lineage.csv',DEST/'command_permutations.csv']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(seeds=SEEDS,variants=KINDS,input_hashes=hashes,target_label_budget=100,
                  primary='transfer_full vs target_only_full on target evaluation raw torque MAE; report paired seeds and daily uncertainty',
                  mechanism_controls='2x2 target-only/transfer and commands/no-commands; additional source command-trajectory permutation',
                  architecture='Shared7input GRU24 -> MLP24/32/1 predicts standardized log torque increment; all3209parameters',
                  source_fit='60epochs max, source-training-period validation patience10, AdamW .001/.0001, batch128, clip1',
                  target_fit='100epochs max, target validation patience15, AdamW .0005/.0001, batch16, clip1; epoch0 eligible for all groups',
                  stopping='Jointly report validation-selected checkpoints; no architecture or hyperparameter search on evaluation',
                  conceptual_scope='Predictive operational-response transfer. Controls observational, no causal or geological interpretation; this20s task is separate from5m primary prototype',
                  interpretation='Accept useful repeatable error reduction in this fixed-budget setting; generic transfer benefit alone does not prove command-specific knowledge')
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    y={g:torch.tensor(raw[g+'_y'],dtype=torch.float32) for g in ['source_train','source_validation','target_train','target_validation']}
    stages=[];metrics=[];predictions=[]
    for seed in SEEDS:
        pretrained={}
        for mode in ['full','no_commands','shuffled_commands']:
            seed_all(seed);model=ResponseModel()
            model,log,bestepoch,initial=fit(model,x_for(raw,'source_train',mode),y['source_train'],x_for(raw,'source_validation',mode),y['source_validation'],60,10,.001,128,False)
            pretrained[mode]=copy.deepcopy(model.state_dict());torch.save(dict(state_dict=model.state_dict(),seed=seed,mode=mode),DEST/'models'/f'pretrain_{mode}_{seed}.pt')
            pd.DataFrame(log).to_csv(DEST/'logs'/f'pretrain_{mode}_{seed}.csv',index=False)
            stages.append(dict(stage='source_pretrain',kind=mode,seed=seed,epochs=len(log),best_epoch=bestepoch,initial_validation_loss=initial,train_labels=5000))
            print('PRETRAIN',mode,seed,'epochs',len(log),'elapsed',round(time.perf_counter()-started,1),flush=True)
        for kind in KINDS:
            seed_all(seed);model=ResponseModel();mode='no_commands' if kind.endswith('no_commands') else 'full'
            if kind.startswith('transfer_'):
                pre='shuffled_commands' if kind=='transfer_shuffled_commands' else mode;model.load_state_dict(pretrained[pre])
            # Target commands remain correct even for shuffled-source pretraining.
            model,log,bestepoch,initial=fit(model,x_for(raw,'target_train',mode),y['target_train'],x_for(raw,'target_validation',mode),y['target_validation'],100,15,.0005,16,True)
            torch.save(dict(state_dict=model.state_dict(),seed=seed,kind=kind),DEST/'models'/f'{kind}_{seed}.pt')
            pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False);model.eval()
            stages.append(dict(stage='target_fit',kind=kind,seed=seed,epochs=len(log),best_epoch=bestepoch,initial_validation_loss=initial,train_labels=100))
            for split in ['validation','evaluation']:
                group='target_'+split;x=x_for(raw,group,mode)
                with torch.no_grad():z=np.concatenate([model(x[j:j+512]).numpy() for j in range(0,len(x),512)])
                logdelta=z*dc['label_delta_std']+dc['label_delta_mean'];pred=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+logdelta,-20,20)))
                truth=raw[group+'_truth'];base=np.expm1(raw[group+'_current_log_T']);e=pred-truth
                metrics.append(dict(model=kind,seed=seed,split=split,n=len(pred),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),skill_percent=100*(1-abs(e).mean()/np.abs(base-truth).mean())))
                for i in range(len(pred)):predictions.append(dict(model=kind,seed=seed,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i]),persistence=float(base[i])))
            pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False)
            print('TARGET',kind,seed,'epochs',len(log),'best',bestepoch,'elapsed',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(stages).to_csv(DEST/'stages.csv',index=False);pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False)
    m=pd.DataFrame(metrics);summary=m.groupby(['model','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();summary.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        t=m[m.split.eq(split)].pivot(index='seed',columns='model',values='MAE')
        for candidate,reference in [('transfer_full','target_only_full'),('transfer_no_commands','target_only_no_commands'),('transfer_full','transfer_no_commands'),('transfer_full','transfer_shuffled_commands'),('target_only_full','target_only_no_commands')]:
            comparisons.append(dict(split=split,model=candidate,reference=reference,improvement_percent=100*(1-t[candidate].mean()/t[reference].mean()),winning_seeds=int(t[candidate].lt(t[reference]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    interaction=[]
    for split in ['validation','evaluation']:
        t=m[m.split.eq(split)].pivot(index='seed',columns='model',values='MAE')
        for seed,r in t.iterrows():interaction.append(dict(split=split,seed=int(seed),full_transfer_reduction=r.target_only_full-r.transfer_full,
                no_command_transfer_reduction=r.target_only_no_commands-r.transfer_no_commands,
                command_transfer_interaction=(r.target_only_full-r.transfer_full)-(r.target_only_no_commands-r.transfer_no_commands)))
    pd.DataFrame(interaction).to_csv(DEST/'factorial_interaction.csv',index=False)
    assert all(hashlib.sha256((DEST/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(source_pretraining_fits=15,target_fits=25,new_neural_fits=40,elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
