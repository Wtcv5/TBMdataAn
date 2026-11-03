"""Freeze and decompose existing source predictions; never train a network."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
from train_direction_tangent import BASE,DEST as SOURCE,ResponseModel,representation,reflect,predict,SEEDS

DEST=BASE.parent/'direction_calibration_v1'
GROUPS=['target_train','target_validation','target_evaluation']


def main():
    DEST.mkdir(exist_ok=True);torch.set_num_threads(2)
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',Path(__file__)]+[SOURCE/'models'/f'source_{s}.pt' for s in SEEDS]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(question='Do source F/n direction contrasts require target calibration, and does calibrated contrast have independent predictive value?',
        frozen_networks='5existing source3209parameter GRUs,zero training or parameter updates; direction protection experiment remains closed',
        decomposition='f=predicted raw log torque increment;fr=same predictor at Fn-sign-reflected input;even=(f+fr)/2;direction=(f-fr)/2',
        scope='Statistical directional contrast of a frozen predictor,not true causal response or physical odd symmetry',
        fit_budget='Only100existing target training labels;1000validation/3000development never fit or select calibration',
        primary='direction_affine:even+beta+alpha*direction versus same2parameter output_affine and even_affine, plus frozen source and5direction-sign nulls; report both validation/development',
        controls=['source_no_calibration','even_no_calibration','persistence','direction_gain1parameter','source_output_offset1parameter',
                  'direction_affine2parameters','whole_output_affine2parameters','even_affine2parameters','5direction_affine_signnull2parameters'],
        objective='Fixed least absolute deviation of log increments on100training points;univariate weighted median or2parameter linear program;no shrinkage/grid/bounds/validation tuning',
        coefficient_scope='Learned target calibration coefficients are diagnostic tools,not a proposed hand-weighted network or algorithm innovation',
        null='Fixed5Rademacher seeds401..405 applied to source direction feature on each target split;retain even term,absdirection,currenttorque,time,budgets;no outcome used for randomization',
        stability='200training-day block refits for2parameteralpha/beta;1000training-day bootstraps for1parameteralpha;leave-one-training-day-out2parameter refits;no heldout refits',
        decision='Continue complex direction-response design only if calibrated direction supplies consistent validation/development gain over frozen/no-direction/generic equal-budget calibration and nulls, with train coefficient support. Otherwise close this mechanism branch.',
        uncertainty='Day-block descriptive intervals; vieweddevelopment and5source seeds are not independent machines. Do not require significance or allseed wins as sole criterion.',
        normalization='Same100target-training-label original protocol;not23label,notzero-label',
        information_time='Source offline pretraining before targetvalidation,notonline-query causality at earlytargettraining dates',
        input_hashes=hashes,new_neural_fits=0,independent_final_test=False)
    pp=DEST/'protocol.json';pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(BASE/'manifest.csv')
    x={g:torch.tensor(representation(a[g+'_x']),dtype=torch.float32) for g in GROUPS}
    result={};replay=[];prior=pd.read_csv(SOURCE/'metrics.csv')
    for seed in SEEDS:
        model=ResponseModel();model.load_state_dict(torch.load(SOURCE/'models'/f'source_{seed}.pt',weights_only=True)['state_dict'])
        assert sum(p.numel() for p in model.parameters())==3209
        for group in GROUPS:
            xx=x[group];rr=reflect(xx,'direction');assert torch.equal(reflect(rr,'direction'),xx)
            f=(predict(model,xx).numpy()*cfg['label_delta_std']+cfg['label_delta_mean']).astype(float)
            fr=(predict(model,rr).numpy()*cfg['label_delta_std']+cfg['label_delta_mean']).astype(float)
            even=(f+fr)/2;direction=(f-fr)/2;assert np.allclose(even+direction,f,atol=1e-14)
            result[f'{seed}_{group}_even']=even;result[f'{seed}_{group}_direction']=direction;result[f'{seed}_{group}_source']=f
            if group!='target_train':
                p=np.maximum(0,np.expm1(np.clip(a[group+'_current_log_T']+f,-20,20)))
                old=prior[(prior.seed==seed)&prior.model.eq('source_frozen')&prior.group.eq(group)].MAE.iloc[0]
                mae=float(abs(p-a[group+'_truth']).mean());assert np.isclose(mae,old,rtol=1e-10,atol=1e-8)
                replay.append(dict(seed=seed,group=group,MAE=mae))
    for group in GROUPS:
        gm=mf[mf.group.eq(group)].sort_values('array_row');result[group+'_truth']=a[group+'_truth'];result[group+'_current_log_T']=a[group+'_current_log_T']
        result[group+'_y']=np.log1p(a[group+'_truth'])-a[group+'_current_log_T'];result[group+'_day']=gm.day.to_numpy(dtype=str)
    np.savez_compressed(DEST/'frozen_components.npz',**result)
    pd.DataFrame(replay).to_csv(DEST/'source_replay.csv',index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()) and hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    (DEST/'extraction_verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=0,reused_source_checkpoints=5,
        prior_source_metrics_reproduced=10,reflection_involution_checked=True,decomposition_checked=True,input_hashes_unchanged=True,
        protocol_hash=ph,components_sha256=hashlib.sha256((DEST/'frozen_components.npz').read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print('Frozen5source checkpoints; source metrics replayed10; no network training.',flush=True)


if __name__=='__main__':main()
