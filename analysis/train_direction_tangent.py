"""Minimal source-response-specific tangent protection, fixed GRU architecture."""
import copy,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector,vector_to_parameters
from train_response_transfer import ResponseModel,fit,seed_all,SEEDS
from probe_operation_direction import features

OUT=Path(__file__).resolve().parent/'outputs';BASE=OUT/'response_transfer_v1';DEST=OUT/'direction_tangent_v1'
GROUPS=['source_train','source_validation','target_train','target_validation','target_evaluation']
VARIANTS=['target_only','finetune','direction_project','inertia_project','random_project','output_project']


def representation(x):
    z=features(x,'signed').reshape(x.shape);z[:,:3,3]=np.abs(z[:,:3,3]);return z


def reflect(x,kind):
    z=x.clone()
    if kind=='direction':z[:,:3,0]=-z[:,:3,0];z[:,:3,2]=-z[:,:3,2]
    elif kind=='inertia':z[:,:3,1]=2*z[:,-1:,1]-z[:,:3,1]
    return z


def flat_jacobian(model,x,kind):
    params=list(model.parameters());rows=[];model.eval()
    for i in range(len(x)):
        value=model(x[i:i+1]).squeeze()
        if kind!='output':value=value-model(reflect(x[i:i+1],kind)).squeeze()
        grad=torch.autograd.grad(value,params)
        rows.append(torch.cat([g.reshape(-1) for g in grad]).detach())
    return torch.stack(rows)


def row_basis(j):
    _,s,v=torch.linalg.svd(j.double(),full_matrices=False)
    tol=max(j.shape)*torch.finfo(torch.float32).eps*s[0]
    rank=int((s>tol).sum());return v[:rank].float(),s,rank,float(tol)


def projected_fit(model,x,y,vx,vy,basis,seed):
    seed_all(seed);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);loss=nn.SmoothL1Loss()
    anchor=parameters_to_vector(model.parameters()).detach().clone();beststate=copy.deepcopy(model.state_dict())
    with torch.no_grad():best=float(loss(model(vx),vy))
    initial=best;bestepoch=0;stale=0;log=[]
    for epoch in range(1,101):
        model.train();total=0.;removed=0.;proposed=0.
        order=np.random.permutation(len(x))
        for start in range(0,len(x),16):
            ix=order[start:start+16];opt.zero_grad();l=loss(model(x[ix]),y[ix]);l.backward();nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
            with torch.no_grad():
                delta=parameters_to_vector(model.parameters())-anchor
                rejected=basis.T@(basis@delta)
                vector_to_parameters(anchor+delta-rejected,model.parameters())
                removed+=float(rejected.norm());proposed+=float(delta.norm())
            total+=float(l.detach())*len(ix)
        model.eval()
        with torch.no_grad():vl=float(loss(model(vx),vy))
        log.append(dict(epoch=epoch,train_loss=total/len(x),validation_loss=vl,cumulative_projection_fraction=removed/max(proposed,1e-12)))
        if vl<best-1e-6:best=vl;bestepoch=epoch;beststate=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=15:break
    model.load_state_dict(beststate);return model,log,bestepoch,initial


def predict(model,x):
    model.eval()
    with torch.no_grad():return torch.cat([model(x[i:i+512]) for i in range(0,len(x),512)])


def main():
    torch.set_num_threads(2);started=time.perf_counter()
    for name in ['models','logs','bases']:(DEST/name).mkdir(parents=True,exist_ok=True)
    inputs=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',Path(__file__)]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    protocol=dict(phase='Minimal neural test after conditional direction evidence; fixed backbone and fit protocol',
        architecture='Existing GRU7to24 + Linear24to32 GELU Linear32to1;3209params,no additional trainable module',
        representation='Past3mean-current deviations forF,n; magnitude deviation forv; currentF/T/n/v,allT history,pasttime retained; command channelszero',
        candidate='Protect source F/n direction-response contrast at100target training contexts during target adaptation',
        contrast='Dtheta(x)=ftheta(x)-ftheta(Rfn(x));Rfn reverses F/n relative-deviation signs only, keeps currentvalues,T,absdeviations/time',
        update='Compute source Jacobian of contrast wrt weights once; standard float32 numerical SVD rank; project cumulative AdamW displacement onto its nullspace each minibatch. No transfer-strength coefficient or rank hyperparameter.',
        guarantee='Exact affine/tangent-subspace weight constraint up to float rounding only. Does NOT guarantee nonlinear contrast preservation; measure actual drift on train/validation/development.',
        controls=VARIANTS+['source_frozen','persistence'],
        random_control='Same rank as response basis, random orthonormal directions in parameters with nonzero source output/contrast gradients',
        output_and_inertia_controls='Protect output Jacobian or pastT-reflection contrast respectively; equal100contexts, intrinsic numerical rank may differ and is reported',
        budgets=dict(source_train=5000,source_validation=800,target_train=100,target_validation=1000,development=3000),
        scaling='Original100target-training-label protocol;not23label,notzero-label',
        source_fit='Existing AdamW.001,batch128,max60epochs,sourcevalidationHuber patience10',
        target_fit='Existing AdamW.0005,batch16,max100epochs,validationHuber patience15,clip1,weightdecay.0001;epoch0eligible. Same minibatch order by seed.',
        source_time='Allsource pretraining before targetvalidation; offline calibration, not online causal use at early target-training dates',
        primary='direction_project versus finetune AND same-rank random_project; report inertia/output controls and actual nonlinear preservation. Require useful held-development improvement with validation direction, no all-seed/significance-only requirement.',
        seeds=SEEDS,planned_neural_fits=35,
        novelty='Projection principle is established OGD,notnew. Candidate specificity is protected conditional F/n response; no originality claim before controls.',
        literature='https://proceedings.mlr.press/v108/farajtabar20a.html',
        input_hashes=hashes,independent_final_test=False)
    pp=DEST/'protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    x={g:torch.tensor(representation(a[g+'_x']),dtype=torch.float32) for g in GROUPS}
    y={g:torch.tensor(a[g+'_y'],dtype=torch.float32) for g in GROUPS}
    metrics=[];predictions=[];stages=[];basisstats=[];drifts=[]
    def record(model,kind,seed,source,anchor,basis=None,jac=None):
        delta=parameters_to_vector(model.parameters()).detach()-anchor
        for g in ['target_validation','target_evaluation']:
            z=predict(model,x[g]).numpy();ld=z*cfg['label_delta_std']+cfg['label_delta_mean']
            pred=np.maximum(0,np.expm1(np.clip(ld+a[g+'_current_log_T'],-20,20)));truth=a[g+'_truth'];err=pred-truth
            metrics.append(dict(model=kind,seed=seed,group=g,n=len(pred),MAE=float(abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),zero_labels=int((truth==0).sum())))
            gm=mf[mf.group.eq(g)].sort_values('array_row')
            for i in range(len(pred)):predictions.append(dict(model=kind,seed=seed,group=g,array_row=i,day=gm.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i])))
        for g in ['target_train','target_validation','target_evaluation']:
            sd=predict(source,x[g])-predict(source,reflect(x[g],'direction'))
            td=predict(model,x[g])-predict(model,reflect(x[g],'direction'))
            drift=float(torch.mean(abs(td-sd)))*cfg['label_delta_std']
            drifts.append(dict(model=kind,seed=seed,group=g,actual_contrast_MAE_log=drift,
                source_contrast_RMS_log=float(torch.sqrt(torch.mean(sd**2)))*cfg['label_delta_std'],parameter_change_norm=float(delta.norm()),
                protected_displacement_norm=float((basis@delta).norm()) if basis is not None else np.nan,
                tangent_contrast_norm=float((jac@delta).norm()) if jac is not None else np.nan))
    for seed in SEEDS:
        seed_all(seed);source=ResponseModel()
        assert sum(p.numel() for p in source.parameters())==3209
        source,log,epoch,initial=fit(source,x['source_train'],y['source_train'],x['source_validation'],y['source_validation'],60,10,.001,128,False)
        torch.save(dict(state_dict=source.state_dict(),seed=seed),DEST/'models'/f'source_{seed}.pt')
        pd.DataFrame(log).to_csv(DEST/'logs'/f'source_{seed}.csv',index=False)
        stages.append(dict(model='source_pretrain',seed=seed,epochs=len(log),best_epoch=epoch,initial_validation_loss=initial))
        anchor=parameters_to_vector(source.parameters()).detach().clone()
        print('SOURCE',seed,'epochs',len(log),'elapsed',round(time.perf_counter()-started,1),flush=True)
        js={k:flat_jacobian(source,x['target_train'],k) for k in ['direction','inertia','output']}
        bases={};ranks={}
        for key,jac in js.items():
            q,s,rank,tol=row_basis(jac);bases[key]=q;ranks[key]=rank
            basisstats.append(dict(seed=seed,kind=key,rank=rank,contexts=len(jac),parameters=jac.shape[1],largest_singular_value=float(s[0]),tolerance=tol,orthogonality_error=float((q@q.T-torch.eye(rank)).abs().max()) if rank else 0))
        active=torch.stack([v.abs().amax(0) for v in js.values()]).amax(0)>0
        generator=torch.Generator().manual_seed(seed+2000)
        random=torch.randn(int(active.sum()),ranks['direction'],generator=generator,dtype=torch.float64)
        qq=torch.linalg.qr(random,mode='reduced').Q.float();rq=torch.zeros(ranks['direction'],len(anchor));rq[:,active]=qq.T;bases['random']=rq
        torch.save(dict(bases=bases,jacobians=js,anchor=anchor,active=active),DEST/'bases'/f'protection_{seed}.pt')
        record(source,'source_frozen',seed,source,anchor)
        for kind in VARIANTS:
            seed_all(seed);model=ResponseModel()
            if kind!='target_only':model.load_state_dict(source.state_dict())
            basis=None;jac=None
            if kind.endswith('_project'):
                key=kind.removesuffix('_project');basis=bases[key];jac=js.get(key)
                model,log,epoch,initial=projected_fit(model,x['target_train'],y['target_train'],x['target_validation'],y['target_validation'],basis,seed)
            else:
                model,log,epoch,initial=fit(model,x['target_train'],y['target_train'],x['target_validation'],y['target_validation'],100,15,.0005,16,True)
            torch.save(dict(state_dict=model.state_dict(),seed=seed,kind=kind),DEST/'models'/f'{kind}_{seed}.pt')
            pd.DataFrame(log).to_csv(DEST/'logs'/f'{kind}_{seed}.csv',index=False)
            stages.append(dict(model=kind,seed=seed,epochs=len(log),best_epoch=epoch,initial_validation_loss=initial))
            record(model,kind,seed,source,anchor,basis,jac)
            print('TARGET',seed,kind,'best_epoch',epoch,'elapsed',round(time.perf_counter()-started,1),flush=True)
        for name,rows in [('metrics',metrics),('predictions',predictions),('stages',stages),('basis_statistics',basisstats),('response_drift',drifts)]:pd.DataFrame(rows).to_csv(DEST/(name+'.csv'),index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    (DEST/'run_complete.json').write_text(json.dumps(dict(status='completed',neural_fits=len(stages),source_fits=5,target_fits=30,
        all3209parameters=True,input_hashes_unchanged=True,protocol_hash=ph,independent_final_test=False),indent=2),encoding='utf-8')
    print(pd.DataFrame(metrics).groupby(['model','group']).MAE.mean().to_string(),flush=True)


if __name__=='__main__':main()
