"""Train a small source predictor; diagnose two-parameter cross-tunnel fitting."""
import copy
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from minimal_twin_dynamics import MinimalTwinDynamics
from audit_minimal_identification import DEST, BASE, OUT

SEEDS=[42,43,44,45,46]
LAMBDAS=[0.,.001,.1,1.]


def source_fit(model,x,features,y,vx,vfeatures,vy,scale):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');saved=None;stale=0;logs=[];best_epoch=0
    for epoch in range(1,41):
        model.train();total=0
        for idx in np.array_split(np.random.permutation(len(x)),np.arange(128,len(x),128)):
            loss=F.smooth_l1_loss(model(x[idx],features[idx])/scale,y[idx]/scale)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=float(loss.detach())*len(idx)
        model.eval()
        with torch.no_grad():vl=float(F.smooth_l1_loss(model(vx,vfeatures)/scale,vy/scale))
        logs.append(dict(epoch=epoch,training_loss=total/len(x),source_validation_loss=vl))
        if vl<best-1e-6:best=vl;saved=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=8:break
    model.load_state_dict(saved);return model,logs,best_epoch


def predicted_delta(model,x,features,kind,alpha):
    if kind=='output_two':return (1+alpha[0])*model(x,features)+alpha[1]
    return model(x,features,alpha,constrained=kind!='unconstrained_damping_two')


def fit_alpha(model,x,features,y,kind,regularization,scale):
    def objective(value):
        alpha=torch.tensor(value,dtype=torch.float64,requires_grad=True)
        pred=predicted_delta(model,x,features,kind,alpha)
        loss=F.smooth_l1_loss(pred/scale,y/scale)+regularization*alpha.square().sum()/2
        if not torch.isfinite(loss):return 1e12+float(np.sum(value*value)),2*value
        grad=torch.autograd.grad(loss,alpha)[0]
        if not torch.isfinite(grad).all():return 1e12+float(np.sum(value*value)),2*value
        return float(loss.detach()),grad.detach().numpy()
    result=minimize(objective,np.zeros(2),jac=True,method='L-BFGS-B',options=dict(maxiter=60,ftol=1e-12,gtol=1e-9,maxls=20))
    return result.x,dict(success=bool(result.success),iterations=int(result.nit),objective=float(result.fun),message=str(result.message))


def decode(delta,current):return np.maximum(0,np.expm1(np.clip(current+delta,-20,20)))


def main():
    torch.set_num_threads(2);started=time.perf_counter()
    for name in ['models','logs']:(DEST/name).mkdir(exist_ok=True)
    cfg=json.loads((BASE/'data_config.json').read_text());a=dict(np.load(DEST/'source_dataset.npz'));t=dict(np.load(BASE/'dataset.npz'));mf=pd.read_csv(BASE/'query_manifest.csv')
    paths=[DEST/'source_dataset.npz',BASE/'dataset.npz',BASE/'data_config.json',BASE/'query_manifest.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(input_hashes=hashes,seeds=SEEDS,lambda_grid=LAMBDAS,source_parameters=521,target_dynamic_parameters=2,target_training_labels=23,target_validation_labels=90,
        source_training='5000train/800source-validation; AdamW .001/wd.0001; batch128;40epochs max;patience8;source validation SmoothL1 only; real nominal20s horizon',
        target_fitting='Frozen source; global device-pair alpha, not per-section alpha; mean standardized-log SmoothL1 + lambda/2||alpha||^2; L-BFGS-B max60 from0;lambda picked by target validation raw MAE, with zero-update candidate',
        models=['source_no_update','dynamic_two','output_two','unconstrained_damping_two','wrong_section_no_update','dynamic_two_wrong_section','persistence'],
        diagnostic='Training-only Jacobians at0andfittedalpha; raw and column-normalized singular values; section deletion refits only at validation-selected seed/lambda; stop-zero deletion diagnostic',
        interpretation='Smallness and numerical rank do not establish identifiability, originality, physical parameter meaning or superiority to the untrained8325prototype')
    (DEST/'training_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sx=torch.tensor(a['source_train_x']);sf=torch.tensor(a['source_train_features']);sy=torch.tensor(a['source_train_delta'])
    vx=torch.tensor(a['source_validation_x']);vf=torch.tensor(a['source_validation_features']);vy=torch.tensor(a['source_validation_delta'])
    x=torch.tensor(t['query_x'],dtype=torch.float64);features=torch.tensor(a['target_features'],dtype=torch.float64);wrong=torch.tensor(a['target_wrong_features'],dtype=torch.float64)
    delta=torch.tensor(np.log1p(t['query_truth'])-t['query_current_log_T'],dtype=torch.float64);train=np.flatnonzero(mf.group.eq('target_train'));val=np.flatnonzero(mf.group.eq('target_validation'))
    scale=cfg['label_delta_std'];metrics=[];predictions=[];fits=[];selected=[];sensitivities=[];jacrows=[];sources=[]
    for seed in SEEDS:
        torch.manual_seed(seed);np.random.seed(seed)
        resumed=(DEST/'models'/f'source_{seed}.pt').exists()
        if resumed:
            model=MinimalTwinDynamics().double();model.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict'])
            log=pd.read_csv(DEST/'logs'/f'source_{seed}.csv').to_dict('records');best=min(log,key=lambda row:row['source_validation_loss'])['epoch']
        else:
            model,log,best=source_fit(MinimalTwinDynamics(),sx,sf,sy,vx,vf,vy,scale)
            pd.DataFrame(log).to_csv(DEST/'logs'/f'source_{seed}.csv',index=False)
        model=model.double().eval()
        for p in model.parameters():p.requires_grad_(False)
        torch.save(dict(state_dict=model.state_dict(),seed=seed),DEST/'models'/f'source_{seed}.pt')
        sources.append(dict(seed=seed,epochs=len(log),best_epoch=best,resumed_checkpoint=resumed))
        with torch.no_grad():base_delta=model(x,features).numpy();wrong_delta=model(x,wrong).numpy()
        values={'source_no_update':base_delta,'wrong_section_no_update':wrong_delta,'persistence':np.zeros(len(x))};alpha_main=None
        for kind in ['dynamic_two','output_two','unconstrained_damping_two']:
            candidates=[dict(alpha=np.zeros(2),regularization=None,validation_mae=float(abs(decode(base_delta[val],t['query_current_log_T'][val])-t['query_truth'][val]).mean()),origin='initial')]
            for reg in LAMBDAS:
                alpha,info=fit_alpha(model,x[train],features[train],delta[train],kind,reg,scale)
                with torch.no_grad():dv=predicted_delta(model,x[val],features[val],kind,torch.tensor(alpha)).numpy()
                mae=float(abs(decode(dv,t['query_current_log_T'][val])-t['query_truth'][val]).mean())
                fits.append(dict(model=kind,seed=seed,regularization=reg,alpha_c=float(alpha[0]),alpha_d=float(alpha[1]),validation_mae=mae,**info))
                if np.isfinite(mae):candidates.append(dict(alpha=alpha,regularization=reg,validation_mae=mae,origin='fitted'))
            chosen=min(candidates,key=lambda v:v['validation_mae']);alpha=chosen['alpha'];selected.append(dict(model=kind,seed=seed,alpha_c=float(alpha[0]),alpha_d=float(alpha[1]),regularization=chosen['regularization'],origin=chosen['origin'],validation_mae=chosen['validation_mae']))
            torch.save(dict(alpha=torch.tensor(alpha),regularization=chosen['regularization'],origin=chosen['origin']),DEST/'models'/f'{kind}_{seed}.pt')
            with torch.no_grad():values[kind]=predicted_delta(model,x,features,kind,torch.tensor(alpha)).numpy()
            if kind=='dynamic_two':
                alpha_main=alpha
                with torch.no_grad():values['dynamic_two_wrong_section']=predicted_delta(model,x,wrong,kind,torch.tensor(alpha)).numpy()
        for point,alpha in [('zero',np.zeros(2)),('fitted',alpha_main)]:
            av=torch.tensor(alpha,requires_grad=True);dp=model(x[train],features[train],av)/scale
            j=np.stack([torch.autograd.grad(dp[i],av,retain_graph=True)[0].numpy() for i in range(len(train))])
            norms=np.sqrt((j*j).sum(0));sing=torch.linalg.svdvals(torch.tensor(j)).numpy();normalized=j/np.maximum(norms,1e-15);nsing=torch.linalg.svdvals(torch.tensor(normalized)).numpy()
            counts=mf.iloc[train].candidate_bin.value_counts();weights=np.array([1/np.sqrt(counts[k]) for k in mf.iloc[train].candidate_bin]);block_sing=torch.linalg.svdvals(torch.tensor(j*weights[:,None])).numpy()
            sensitivities.append(dict(seed=seed,point=point,coupling_column_norm=norms[0],damping_column_norm=norms[1],singular_max=sing[0],singular_min=sing[1],condition_number=sing[0]/max(sing[1],1e-300),
                normalized_condition_number=nsing[0]/max(nsing[1],1e-300),numerical_rank=int(torch.linalg.matrix_rank(torch.tensor(j))),section_balanced_singular_min=block_sing[1]))
            for i,row in enumerate(train):jacrows.append(dict(seed=seed,point=point,array_row=int(row),candidate_bin=int(mf.candidate_bin.iloc[row]),d_delta_d_coupling=float(j[i,0]),d_delta_d_damping=float(j[i,1])))
        for kind,dv in values.items():
            for split,group in [('validation','target_validation'),('evaluation','target_evaluation')]:
                ix=np.flatnonzero(mf.group.eq(group));pred=decode(dv[ix],t['query_current_log_T'][ix]);truth=t['query_truth'][ix];e=pred-truth;persist=np.expm1(t['query_current_log_T'][ix])
                metrics.append(dict(model=kind,seed=seed,split=split,n=len(ix),MAE=float(abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),skill_percent=100*(1-abs(e).mean()/abs(persist-truth).mean())))
                for j,row in enumerate(ix):predictions.append(dict(model=kind,seed=seed,split=split,array_row=int(row),truth=float(truth[j]),prediction=float(pred[j])))
        pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False);pd.DataFrame(selected).to_csv(DEST/'selected_parameters.csv',index=False)
        print('SEED',seed,'epochs',len(log),'dynamic alpha',alpha_main.tolist(),'seconds',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(fits).to_csv(DEST/'parameter_fits.csv',index=False);pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False);pd.DataFrame(sources).to_csv(DEST/'source_runs.csv',index=False)
    pd.DataFrame(sensitivities).to_csv(DEST/'sensitivity.csv',index=False);pd.DataFrame(jacrows).to_csv(DEST/'training_jacobians.csv',index=False)
    m=pd.DataFrame(metrics);summary=m.groupby(['model','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),skill_mean=('skill_percent','mean')).reset_index();summary.to_csv(DEST/'summary.csv',index=False)
    ss=pd.DataFrame(selected);best=ss[ss.model.eq('dynamic_two')].sort_values(['validation_mae','seed']).iloc[0];seed=int(best.seed)
    model=MinimalTwinDynamics().double();model.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict']);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    reg=float(best.regularization) if pd.notna(best.regularization) else 1.;diagnostics=[]
    for section in sorted(mf.iloc[train].candidate_bin.unique()):
        ix=train[mf.iloc[train].candidate_bin.to_numpy()!=section];alpha,info=fit_alpha(model,x[ix],features[ix],delta[ix],'dynamic_two',reg,scale)
        diagnostics.append(dict(seed=seed,omitted_section=int(section),n=len(ix),alpha_c=float(alpha[0]),alpha_d=float(alpha[1]),regularization=reg,**info))
    stops=train[t['query_truth'][train]==0]
    if len(stops):
        ix=train[~np.isin(train,stops)];alpha,info=fit_alpha(model,x[ix],features[ix],delta[ix],'dynamic_two',reg,scale)
        diagnostics.append(dict(seed=seed,omitted_section='stop_zero_windows',n=len(ix),alpha_c=float(alpha[0]),alpha_d=float(alpha[1]),regularization=reg,**info))
    pd.DataFrame(diagnostics).to_csv(DEST/'section_deletion_diagnostics.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(source_neural_fits=5,target_two_parameter_solves=len(fits),diagnostic_refits=len(diagnostics),diagnostic_seed_chosen_by_validation=seed,
        source_parameters=521,target_parameters=2,elapsed_seconds=time.perf_counter()-started,input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print(pd.DataFrame(sensitivities).to_string(index=False),flush=True)


if __name__=='__main__':main()
