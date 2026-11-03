"""Conditional information probes, not a proposed prediction architecture."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_response_transfer import ResponseModel,SEEDS
from prepare_local_response_value import DEST,BASE,OUT

REGULARIZATIONS=[.1,1.,10.,100.]


def ridge_fit(x,y,regularization):
    mean=x.mean(0);std=np.maximum(x.std(0),.05);z=torch.tensor((x-mean)/std,dtype=torch.float64);target=torch.tensor(y-y.mean(),dtype=torch.float64)
    weight=torch.linalg.solve(z.T@z+regularization*torch.eye(z.shape[1],dtype=torch.float64),z.T@target).numpy()
    return dict(mean=mean,std=std,weight=weight,intercept=float(y.mean()))


def ridge_predict(model,x):return ((x-model['mean'])/model['std'])@model['weight']+model['intercept']


def decode(delta,current):return np.maximum(0,np.expm1(np.clip(delta+current,-20,20)))


def convert(x,new,old):
    y=x.copy();y[:,:,:6]=(x[:,:,:6]*np.array(new['input_std'])+np.array(new['input_mean'])-np.array(old['input_mean']))/np.array(old['input_std']);return torch.tensor(y,dtype=torch.float32)


def source_delta(model,x,cfg):
    with torch.no_grad():z=torch.cat([model(x[i:i+512]) for i in range(0,len(x),512)]).numpy()
    return z*cfg['label_delta_std']+cfg['label_delta_mean']


def source_statistics(pool,indices,mask,residual,permuted_residual=None):
    safe=np.maximum(indices,0);w=mask.astype(float);n=np.maximum(w.sum(1),1)
    static=(pool[safe,-1,:6]*w[:,:,None]).sum(1)/n[:,None]
    r=(residual if permuted_residual is None else permuted_residual)[safe]
    mean=(r*w).sum(1)/n;std=np.sqrt((((r-mean[:,None])**2)*w).sum(1)/n)
    return static,np.c_[mean,std]


def main():
    torch.set_num_threads(2);(DEST/'models').mkdir(exist_ok=True)
    a=dict(np.load(DEST/'matching.npz'));t=dict(np.load(BASE/'dataset.npz'));new=json.loads((BASE/'data_config.json').read_text());old=json.loads((OUT/'response_transfer_v1/data_config.json').read_text())
    mf=pd.read_csv(BASE/'query_manifest.csv');match=pd.read_csv(DEST/'matching_manifest.csv');strict=match.status.eq('strict_overlap').to_numpy()
    cohorts={split:np.flatnonzero(strict&mf.group.eq('target_'+split).to_numpy()) for split in ['train','validation','evaluation']}
    assert [len(cohorts[k]) for k in ['train','validation','evaluation']]==[10,59,63]
    model_paths=[OUT/'response_transfer_v1/models'/f'pretrain_full_{s}.pt' for s in SEEDS]
    paths=[DEST/'matching.npz',DEST/'matching_manifest.csv',BASE/'dataset.npz',BASE/'data_config.json',OUT/'response_transfer_v1/data_config.json']+model_paths
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(input_hashes=hashes,neural_fits=0,reused_source_checkpoints=5,strict_counts={k:len(v) for k,v in cohorts.items()},
        purpose='Test candidate-section dynamic information conditional on target history and fixed nonlinear global source response, under measured operating overlap',
        global_conditioner='Existing3209parameterGRU source pretraining; normalizers had100target training labels. Do not call this10total-label forecasting.',
        source_dynamic='Known historical source log torque increment minus frozen source-predictor increment on that source history; source states separate from dynamic residual',
        probe='Ridge of raw log target increment, standardized features from strict10train only, mean-unpenalized intercept; lambda selected from fixed grid using strict59validation raw MAE',
        lambda_grid=REGULARIZATIONS,limitations='Ridge probes may miss nonlinear conditional information; already-examined developmental63queries; matching controls measured covariates, not all confounding or certified geology')
    (DEST/'probe_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    query=convert(t['query_x'],new,old);pool=convert(a['pool_x'],new,old)
    source_truth=a['pool_response']*new['label_delta_std']+new['label_delta_mean'];target=np.log1p(t['query_truth'])-t['query_current_log_T']
    history=t['query_x'].reshape(len(query),-1);rows=[];predictions=[];fits=[];selected=[];feature_data={}
    for seed,path in zip(SEEDS,model_paths):
        model=ResponseModel();model.load_state_dict(torch.load(path,weights_only=True)['state_dict']);model.eval()
        baseline=source_delta(model,query,old);ps=source_delta(model,pool,old);residual=source_truth-ps
        # Permute response values, holding each original source input and prediction fixed.
        permuted=source_truth[a['permutation']]-ps
        cs,cd=source_statistics(a['pool_x'],a['correct'],a['mask'],residual)
        ws,wd=source_statistics(a['pool_x'],a['wrong'],a['mask'],residual)
        gs,gd=source_statistics(a['pool_x'],a['global_match'],a['mask'],residual)
        _,pdyn=source_statistics(a['pool_x'],a['correct'],a['mask'],residual,permuted)
        global_features=np.c_[history,baseline]
        features=dict(target_history=history,global_response=global_features,correct_static=np.c_[global_features,cs],
            correct_dynamic=np.c_[global_features,cs,cd],matched_wrong_dynamic=np.c_[global_features,ws,wd],
            correct_static_wrong_response=np.c_[global_features,cs,wd],correct_permuted_response=np.c_[global_features,cs,pdyn],
            global_matched_dynamic=np.c_[global_features,gs,gd])
        feature_data[f'global_source_delta_{seed}']=baseline;feature_data[f'pool_source_delta_{seed}']=ps
        for name,feat in features.items():
            feature_data[f'{name}_{seed}']=feat;best=None
            for reg in REGULARIZATIONS:
                ridge=ridge_fit(feat[cohorts['train']],target[cohorts['train']],reg);delta=ridge_predict(ridge,feat[cohorts['validation']]);val=decode(delta,t['query_current_log_T'][cohorts['validation']])
                mae=float(abs(val-t['query_truth'][cohorts['validation']]).mean());fits.append(dict(model=name,seed=seed,regularization=reg,validation_mae=mae))
                if best is None or mae<best[0]:best=(mae,reg,ridge)
            val,reg,ridge=best;selected.append(dict(model=name,seed=seed,regularization=reg,validation_mae=val,features=feat.shape[1]))
            torch.save({k:torch.tensor(v) for k,v in ridge.items()},DEST/'models'/f'{name}_{seed}.pt')
            for split in ['validation','evaluation']:
                ix=cohorts[split];pred=decode(ridge_predict(ridge,feat[ix]),t['query_current_log_T'][ix]);truth=t['query_truth'][ix];e=pred-truth;persist=np.expm1(t['query_current_log_T'][ix])
                rows.append(dict(model=name,seed=seed,split=split,n=len(ix),MAE=float(abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),skill_percent=100*(1-abs(e).mean()/abs(persist-truth).mean())))
                for j,row in enumerate(ix):predictions.append(dict(model=name,seed=seed,split=split,array_row=int(row),candidate_bin=int(t['query_bin'][row]),truth=float(truth[j]),prediction=float(pred[j])))
        for split in ['validation','evaluation']:
            ix=cohorts[split];truth=t['query_truth'][ix];pred=np.expm1(t['query_current_log_T'][ix]);e=pred-truth
            rows.append(dict(model='persistence',seed=seed,split=split,n=len(ix),MAE=float(abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),skill_percent=0.))
            for j,row in enumerate(ix):predictions.append(dict(model='persistence',seed=seed,split=split,array_row=int(row),candidate_bin=int(t['query_bin'][row]),truth=float(truth[j]),prediction=float(pred[j])))
    np.savez_compressed(DEST/'probe_features.npz',**feature_data)
    m=pd.DataFrame(rows);m.to_csv(DEST/'metrics.csv',index=False);pd.DataFrame(predictions).to_csv(DEST/'predictions.csv',index=False)
    pd.DataFrame(fits).to_csv(DEST/'ridge_fits.csv',index=False);pd.DataFrame(selected).to_csv(DEST/'selected_models.csv',index=False)
    summary=m.groupby(['model','split']).agg(MAE_mean=('MAE','mean'),MAE_std=('MAE','std')).reset_index();summary.to_csv(DEST/'summary.csv',index=False)
    comparisons=[]
    for split,g in m.groupby('split'):
        pivot=g.pivot(index='seed',columns='model',values='MAE')
        for ref in ['target_history','global_response','correct_static','matched_wrong_dynamic','correct_static_wrong_response','correct_permuted_response','global_matched_dynamic','persistence']:
            comparisons.append(dict(split=split,reference=ref,improvement_percent=100*(1-pivot.correct_dynamic.mean()/pivot[ref].mean()),winning_seeds=int(pivot.correct_dynamic.lt(pivot[ref]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'run_complete.json').write_text(json.dumps(dict(neural_fits=0,reused_neural_checkpoints=5,ridge_fits=len(fits),final_ridge_models=len(selected),input_hashes_unchanged=True),indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
