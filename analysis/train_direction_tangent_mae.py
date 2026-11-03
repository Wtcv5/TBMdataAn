"""Uniform validation-MAE selection sensitivity; preserve the original run."""
import copy,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector,vector_to_parameters
from train_direction_tangent import DEST as PREV,BASE,OUT,ResponseModel,representation,reflect,predict,seed_all,SEEDS,VARIANTS

DEST=OUT/'direction_tangent_mae_v1'


def validation_mae(model,x,current,truth,cfg):
    z=predict(model,x).numpy();delta=z*cfg['label_delta_std']+cfg['label_delta_mean']
    pred=np.maximum(0,np.expm1(np.clip(current+delta,-20,20)));return float(abs(pred-truth).mean())


def train(model,x,y,vx,current,truth,cfg,basis,seed):
    seed_all(seed);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);loss=nn.SmoothL1Loss()
    anchor=parameters_to_vector(model.parameters()).detach().clone();beststate=copy.deepcopy(model.state_dict())
    best=validation_mae(model,vx,current,truth,cfg);initial=best;stale=0;epochbest=0;log=[]
    for epoch in range(1,101):
        model.train();total=0.;order=np.random.permutation(len(x))
        for start in range(0,len(x),16):
            ix=order[start:start+16];opt.zero_grad();l=loss(model(x[ix]),y[ix]);l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            if basis is not None:
                with torch.no_grad():
                    delta=parameters_to_vector(model.parameters())-anchor
                    vector_to_parameters(anchor+delta-basis.T@(basis@delta),model.parameters())
            total+=float(l.detach())*len(ix)
        vl=validation_mae(model,vx,current,truth,cfg);log.append(dict(epoch=epoch,train_Huber=total/len(x),validation_MAE=vl))
        if vl<best-1e-6:best=vl;beststate=copy.deepcopy(model.state_dict());epochbest=epoch;stale=0
        else:stale+=1
        if stale>=15:break
    model.load_state_dict(beststate);return model,log,epochbest,initial


def main():
    torch.set_num_threads(2);started=time.perf_counter()
    for name in ['models','logs']:(DEST/name).mkdir(parents=True,exist_ok=True)
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',PREV/'protocol.json',Path(__file__)]
    paths += [PREV/'models'/f'source_{s}.pt' for s in SEEDS]+[PREV/'bases'/f'protection_{s}.pt' for s in SEEDS]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(purpose='Uniform engineering-metric checkpoint-selection sensitivity after the original Huber-selected run',
        changes='Only target validation selector becomes raw-unit MAE; same architecture,inputrepresentation,sourceweights,bases,optimizer,epochs/patience,batchorder,labels,budgets',
        source_weights='Reuse5existing source checkpoints;0source retraining',
        target_fits=30,variants=VARIANTS,seeds=SEEDS,
        guarantee='Original results remain unchanged. This follows examination of original development and is exploratory,not independent validation.',
        candidate_rule='Every target variant includes epoch0; validationMAE only, no development choices; gradients still Huber',
        protected_quantity='Samefixedsourcecontrast tangent subspace;actual nonlinear drift separately measured',
        input_hashes=hashes,independent_final_test=False)
    pp=DEST/'protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    x={g:torch.tensor(representation(a[g+'_x']),dtype=torch.float32) for g in ['target_train','target_validation','target_evaluation']}
    y=torch.tensor(a['target_train_y'],dtype=torch.float32);metrics=[];predictions=[];drifts=[];stages=[]
    for seed in SEEDS:
        source=ResponseModel();source.load_state_dict(torch.load(PREV/'models'/f'source_{seed}.pt',weights_only=True)['state_dict'])
        protection=torch.load(PREV/'bases'/f'protection_{seed}.pt',weights_only=True);anchor=protection['anchor']
        for kind in ['source_frozen']+VARIANTS:
            basis=None
            if kind=='source_frozen':model=copy.deepcopy(source)
            else:
                seed_all(seed);model=ResponseModel()
                if kind!='target_only':model.load_state_dict(source.state_dict())
                if kind.endswith('_project'):basis=protection['bases'][kind.removesuffix('_project')]
                model,log,epoch,initial=train(model,x['target_train'],y,x['target_validation'],a['target_validation_current_log_T'],a['target_validation_truth'],cfg,basis,seed)
                stages.append(dict(model=kind,seed=seed,epochs=len(log),best_epoch=epoch,initial_validation_MAE=initial))
                torch.save(dict(state_dict=model.state_dict(),seed=seed,kind=kind),DEST/'models'/f'{kind}_{seed}.pt')
                pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
                print(seed,kind,'best',epoch,'elapsed',round(time.perf_counter()-started,1),flush=True)
            delta=parameters_to_vector(model.parameters()).detach()-anchor
            for g in ['target_validation','target_evaluation']:
                z=predict(model,x[g]).numpy();ld=z*cfg['label_delta_std']+cfg['label_delta_mean'];pred=np.maximum(0,np.expm1(np.clip(a[g+'_current_log_T']+ld,-20,20)))
                truth=a[g+'_truth'];err=pred-truth;gm=mf[mf.group.eq(g)].sort_values('array_row')
                metrics.append(dict(model=kind,seed=seed,group=g,n=len(pred),MAE=float(abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),zero_labels=int((truth==0).sum())))
                for i in range(len(pred)):predictions.append(dict(model=kind,seed=seed,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
            for g in ['target_train','target_validation','target_evaluation']:
                sd=predict(source,x[g])-predict(source,reflect(x[g],'direction'));td=predict(model,x[g])-predict(model,reflect(x[g],'direction'))
                drifts.append(dict(model=kind,seed=seed,group=g,actual_contrast_MAE_log=float(torch.mean(abs(td-sd)))*cfg['label_delta_std'],
                    parameter_change_norm=float(delta.norm()),protected_displacement_norm=float((basis@delta).norm()) if basis is not None else np.nan))
        for name,data in [('metrics',metrics),('predictions',predictions),('response_drift',drifts),('stages',stages)]:pd.DataFrame(data).to_csv(DEST/(name+'.csv'),index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    (DEST/'run_complete.json').write_text(json.dumps(dict(status='completed',new_neural_fits=len(stages),reused_source_checkpoints=5,
        source_retraining=0,all3209parameters=True,input_hashes_unchanged=True,protocol_hash=ph,independent_final_test=False),indent=2),encoding='utf-8')
    print(pd.DataFrame(metrics).groupby(['model','group']).MAE.mean().to_string(),flush=True)


if __name__=='__main__':main()
