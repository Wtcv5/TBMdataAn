"""One preregistered power-covariant coordinate-transport experiment."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from prepare_response_transfer import eligible,thin,balanced,FIELDS

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'power_transport_v1'
GROUPS=['source_train','source_validation','target_train','target_validation','target_evaluation']


def main():
    DEST.mkdir(exist_ok=True)
    protocol=dict(hypothesis='Cross-tunnel discrepancy can be represented by a coordinated force/length rescaling while retaining the frozen source nonlinear response shape.',
        scientific_question='Can sparse target labels explain domain differences by power-covariant input coordinates rather than changing the response function?',
        transform='F_source=a*F_target;T_source=a*b*T_target;v_source=b*v_target;n_source=n_target;vset_source=b*vset_target;nset unchanged;time/horizon unchanged;outputT divided bya*b;a,b positive.',
        physical_motivation='Axial-work-rate F*v and rotational-work-rate T*n transform by the same factor a*b. This is dimensional covariance,not an assertion of energy conservation or certified net cutter work.',
        assumptions='Comparable n/time coordinate and scale-related operation conditions; gross recordedF,T may include losses;the constrained relation may fail. No SI power/specific energy values computed.',
        preserved='All3209source GRU weights and nonlinear response shape;only2positive coordinate scales fitted with target labels.',
        adapted='Force-like and length-like domain coordinates inferred from100mature target labels;do not interpret fitted scales as actual cutter geometry or rock parameters.',
        original_architecture='GRU7to24+Linear24to32 GELU Linear32to1;no extra network;2nuisance scalars for proposed transport',
        controls=['source_frozen','target_only','plain_finetune','power_transport2','untied_F_T2','free_coordinates4','output_affine2','domain_zscore','persistence'],
        same_parameter_control='untied_F_T2 scales F andT independently while leavingv unchanged;output_affine2 fits slope/intercept of predicted logincrement. Must exceed these to claim useful tied transport.',
        free_control='4independent F/T/n/v positive scales;corresponding setpoints follow velocity coordinates;no power tying',
        normalization_control='Source/target training-only marginal log-coordinate z-score mapping with exact inverse output mapping;not called novel',
        budgets='Each direction:source<=5000train/<=800validation;target100train/1000validation/3000development.Original normalizers100targetlabels. Validation selection labels included in information cost.',
        directions=['TBM10_to_TBM9','TBM9_to_TBM10'],seeds=[42,43,44,45,46],
        source_models='Forward reuse5original pretrain_full checkpoints (not direction-network checkpoints). Reverse train5sameGRUs on first80%sourceactive days,last20%sourcevalidation,before targetvalidation.',
        target_optimization='All use original100epoch/batch16/patience15/epoch0 eligibility;raw targetMAE divided by fixed targettrain meanTorque is training loss;validation rawMAE selects checkpoints. NNlr.0005;lowdimlr.02;AdamW.0001;no tuning after outcomes.',
        calibration_initialization='Identity coordinates;output-affine slope1/intercept0;one initialization, no restart search. Report convergence/identifiability;do not rescue failures with further forms.',
        label_rules='Same4realhistory and20..25s futureT task;all futurestop zeros retained;no future controls or new target label budget',
        primary='Power2versus ordinaryfinetune,untied2,outputaffine2,anddomainnormalization. Require consistent useful benefit in validation/development of both directions or an input-defined engineering regime fixed below;not allseed/significance-only criterion.',
        regime='Secondary input-defined highmotion: historyRMS log n/v changes exceed targettrain75pct;no outcome-based subsetting.',
        mechanism_checks='Exact work-rate covariance algebra;identity replay;source weights unchanged;2scale sensitivity/rank at selected fit;whole-table controls;direction-specific errors and day-block uncertainty.',
        failure_rule='If transport fails same-budgetgeneric controls or scales unstable without independent predictive value, reject this hypothesis. No new branches/modules/calibration form in this run.',
        novelty_boundary='TBM mechanical invariant transformation and geometry-informed transfer already published/proposed. This is a falsifiable sparse-label joint-coordinate identification candidate,not established originality or a physics law.',
        literature=['https://link.springer.com/article/10.1007/s11440-025-02656-1','https://link.springer.com/article/10.1007/s10064-024-03670-5','https://ssrn.com/abstract=7608016'],
        closed_branches='ODE/orthogonalreconstruction/directionprotection/directioncalibration remain closed;no signed-direction reflection used.',
        independent_final_test=False)
    (DEST/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    forward=OUT/'response_transfer_v1';reverse=OUT/'operation_reverse_v1'
    hashes={};coverage=[]
    for direction,base in [('TBM10_to_TBM9',forward),('TBM9_to_TBM10',reverse)]:
        folder=DEST/direction;folder.mkdir(exist_ok=True)
        paths=[base/'dataset.npz',base/'data_config.json',base/'manifest.csv']
        hashes.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
        a=dict(np.load(base/'dataset.npz'));cfg=json.loads((base/'data_config.json').read_text());mf=pd.read_csv(base/'manifest.csv')
        if direction=='TBM9_to_TBM10':
            path=OUT/'response_knowledge_v1/TBM9_commands.parquet';hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            d=pd.read_parquet(path);vs=np.datetime64('2024-01-27T00:07:50');es=np.datetime64('2024-04-07T22:17:20')
            ix,future,phase=eligible(d,vs,es);train=ix[phase[ix]=='train'];days=np.unique(d.time.iloc[train].dt.floor('D').to_numpy());cut=days[int(len(days)*.8)]
            chosen={}
            for group,mask,budget,seed in [('source_train',d.time.iloc[train].dt.floor('D').to_numpy()<cut,5000,20261121),
                    ('source_validation',d.time.iloc[train].dt.floor('D').to_numpy()>=cut,800,20261122)]:
                chosen[group]=balanced(d,thin(d,train[mask],future),budget,seed)
            records=[];raw=d[FIELDS].to_numpy();times=d.time.to_numpy(dtype='datetime64[ns]')
            for group,ids in chosen.items():
                x=np.zeros((len(ids),4,7),np.float32);truth=d['T'].iloc[future[ids]].to_numpy();cur=np.log1p(d['T'].iloc[ids].to_numpy())
                for j,i in enumerate(ids):
                    h=np.arange(i-3,i+1);x[j,:,:6]=np.log1p(raw[h]);x[j,:,6]=(times[h]-times[i])/np.timedelta64(1,'s')/60
                    records.append(dict(group=group,array_row=j,machine='TBM9',query_row=int(i),label_row=int(future[i]),day=str(d.time.iloc[i].date()),history_start=str(d.time.iloc[i-3]),query_time=str(d.time.iloc[i]),label_time=str(d.time.iloc[future[i]]),truth=float(truth[j]),current_T=float(np.expm1(cur[j]))))
                x[:,:,:6]=(x[:,:,:6]-np.array(cfg['input_mean']))/np.array(cfg['input_std']);a[group+'_x']=x;a[group+'_truth']=truth;a[group+'_current_log_T']=cur;a[group+'_y']=np.log1p(truth)-cur
            mf=pd.concat([pd.DataFrame(records),mf[mf.group.str.startswith('target_')]],ignore_index=True)
            for group in GROUPS:a[group+'_y']=(a[group+'_y']-cfg['label_delta_mean'])/cfg['label_delta_std']
        keep={k:v for k,v in a.items() if any(k.startswith(g+'_') for g in GROUPS) and 'shuffled' not in k}
        np.savez_compressed(folder/'dataset.npz',**keep);mf.to_csv(folder/'manifest.csv',index=False)
        (folder/'data_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        for g in GROUPS:
            part=mf[mf.group.eq(g)];coverage.append(dict(direction=direction,group=g,n=len(keep[g+'_x']),days=part.day.nunique(),latest_label=part.label_time.max(),zero_labels=int((keep[g+'_truth']==0).sum())))
        assert len(keep['target_train_y'])==100 and len(keep['source_validation_y'])>0
        assert pd.to_datetime(mf[mf.group.eq('source_validation')].label_time).max()<pd.to_datetime(mf[mf.group.eq('target_validation')].history_start).min()
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    pd.DataFrame(coverage).to_csv(DEST/'coverage.csv',index=False)
    (DEST/'preparation_verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=0,input_hashes=hashes,raw_inputs_unchanged=True),indent=2),encoding='utf-8')
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)


if __name__=='__main__':main()
