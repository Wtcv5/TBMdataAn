"""Fixed information probes: source operation response beyond torque inertia."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

OUT=Path(__file__).resolve().parent/'outputs'
BASE=OUT/'response_transfer_v1'
DEST=OUT/'operation_inertia_v1'
GROUPS=['source_train','source_validation','target_train','target_validation','target_evaluation']
NULL_SEEDS=[101,102,103,104,105]


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def view(x,kind):
    z=x.copy()
    if kind=='inertia':z[:,:,[0,2,3,4,5]]=0
    elif kind=='no_commands':z[:,:,4:6]=0
    return z.reshape(len(x),-1)


def estimator():
    return HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.1,max_iter=80,
        max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=.1,early_stopping=False,random_state=42)


def decode(delta,current):return np.maximum(0,np.expm1(np.clip(delta+current,-20,20)))


def conditional_permutation(x,mf,seed):
    # Preserve torque trajectories, days and exact 4-observation timing patterns.
    # Exchange the five operating/load histories as one intact block.
    inertia=np.c_[x[:,:,1],np.diff(x[:,:,1],axis=1)]
    scale=np.maximum(inertia.std(0),.05);rng=np.random.default_rng(seed)
    frame=pd.DataFrame({'day':mf.day.to_numpy(),
        'timing':[tuple(np.round(r*60,3)) for r in x[:,:,6]]})
    donor=np.arange(len(x));distance=np.zeros(len(x))
    for _,g in frame.groupby(['day','timing'],sort=True):
        ids=g.index.to_numpy()
        if len(ids)<2:continue
        for i in ids:
            candidates=ids[ids!=i]
            d=np.sqrt(np.mean(((inertia[candidates]-inertia[i])/scale)**2,axis=1))
            near=np.argsort(d,kind='stable')[:10];j=int(rng.choice(near))
            donor[i]=candidates[j];distance[i]=d[j]
    result=x.copy();result[:,:,[0,2,3,4,5]]=x[donor][:,:,[0,2,3,4,5]]
    assert np.array_equal(result[:,:,1],x[:,:,1]) and np.array_equal(result[:,:,6],x[:,:,6])
    assert np.array_equal(mf.day.to_numpy()[donor],mf.day.to_numpy())
    assert np.array_equal(x[donor,:,6],x[:,:,6])
    return result,donor,distance


def main():
    DEST.mkdir(exist_ok=True)
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv',Path(__file__)]
    hashes={str(p.relative_to(OUT.parent)):digest(p) for p in paths}
    data=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    mf=pd.read_csv(BASE/'manifest.csv')
    sm=mf[mf.group.eq('source_train')].sort_values('array_row').reset_index(drop=True)
    protocol=dict(question='Does source operation/load response carry predictive information beyond transferred torque inertia?',
        distinction='No-commands still contains F,n,v and is not torque-only. Test torque history+timing explicitly.',
        dataset='Existing100target train/1000validation/3000development windows; same future20..25s task, all stop/zero labels retained',
        source_budget=5000,source_validation=800,target_training_labels=100,target_validation_labels=1000,
        normalization='Existing fixed100target-training-label protocol, same for every arm; not23-label or zero-label transfer',
        frozen_backbone='Non-neural information probe only: HistGB absolute_error,80iterations,7leaves,min10leaf,L2.1,lr.1,no earlystop or parameter selection',
        representation='Source operation-specific score = full source conditional log increment minus torque-history-only source conditional log increment',
        primary='Target full-input probe + source inertia + aligned source operation score versus same probe + source inertia alone',
        null='5 source conditional block replacements: retain exact torque history, day and all3time intervals; choose donor operation block among10nearest torque histories; labels unchanged; no target outcomes used',
        controls=['target torque only','target full inputs','target torque+source inertia','target full+source inertia',
                  'target full+source inertia+source no-command increment','target full+source inertia+aligned source operation increment',
                  'target full+source inertia+each5conditionally disrupted source operation increments'],
        fairness='Every target probe receives30columns with absent channels zero; identical estimator and same100train labels. No averaging target predictions or hand-tuned transfer coefficient.',
        null_caveat='Conditional replacement only approximate; narrow torque donor mismatches reported. It tests observational association and may create inconsistent operating states; not causal intervention.',
        regimes='All; operation-changing: max standardized history difference norm acrossF,n,v,n_set,v_set >targettrain75pct; torque-quiet: torque-history range <=targettrain50pct. Fixed before new outcome results.',
        source_time='Offline source pretraining and target calibration both finish before target validation. Source pretraining extends after early target-training queries; do not call query-causal online training.',
        decision='Require aligned source score to improve over source-inertia control and conditional source null controls in validation and development, or in a predeclared meaningful regime with stated coverage; report day-block uncertainty without an all-seed/significance-only rule.',
        limitations='One source-target direction, repeatedly examined development cohort; negative probe cannot disprove all nonlinear information; positive probe cannot establish physical parameter identification.',
        input_hashes=hashes,new_neural_fits=0,null_seeds=NULL_SEEDS)
    protocol_path=DEST/'protocol.json';protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    protocol_hash=digest(protocol_path)
    x={g:data[g+'_x'] for g in GROUPS}
    y={g:data[g+'_y']*cfg['label_delta_std']+cfg['label_delta_mean'] for g in GROUPS}
    pre={};source_scores={g:{} for g in GROUPS};source_metrics=[];donors=[];fit_count=0
    source_variants=['inertia','full','no_commands']+[f'null_{s}' for s in NULL_SEEDS]
    for kind in source_variants:
        source_x=x['source_train']
        if kind.startswith('null_'):
            seed=int(kind.split('_')[1]);source_x,ix,dist=conditional_permutation(source_x,sm,seed)
            donors.extend(dict(seed=seed,array_row=i,donor_row=int(j),changed=bool(i!=j),torque_distance=float(dist[i])) for i,j in enumerate(ix))
        mode=kind if kind in ['inertia','no_commands'] else 'full'
        model=estimator();model.fit(view(source_x,mode),y['source_train']);fit_count+=1;pre[kind]=model
        for g in GROUPS:source_scores[g][kind]=model.predict(view(x[g],mode))
        for g in ['source_validation','target_validation','target_evaluation']:
            pred=decode(source_scores[g][kind],data[g+'_current_log_T'])
            source_metrics.append(dict(model=kind,group=g,n=len(pred),MAE=float(abs(pred-data[g+'_truth']).mean())))
        print('source diagnostic',kind,flush=True)
    # Use the source response differences as information features, not as a
    # manually weighted prediction ensemble. The target estimator is fixed.
    variants=['target_inertia','target_full','transfer_inertia','full_source_inertia',
              'full_source_load','full_source_operations']+[f'full_source_null_{s}' for s in NULL_SEEDS]
    features={};target_scores={};offsets=[]
    for kind in variants:
        features[kind]={}
        for g in GROUPS:
            mode='inertia' if kind in ['target_inertia','transfer_inertia'] else 'full'
            f=np.zeros((len(x[g]),30));f[:,:28]=view(x[g],mode)
            if kind not in ['target_inertia','target_full']:f[:,28]=source_scores[g]['inertia']
            if kind=='full_source_load':f[:,29]=source_scores[g]['no_commands']-source_scores[g]['inertia']
            elif kind=='full_source_operations':f[:,29]=source_scores[g]['full']-source_scores[g]['inertia']
            elif kind.startswith('full_source_null_'):
                f[:,29]=source_scores[g]['null_'+kind.rsplit('_',1)[1]]-source_scores[g]['inertia']
            features[kind][g]=f
        model=estimator();model.fit(features[kind]['target_train'],y['target_train']);fit_count+=1
        target_scores[kind]={g:model.predict(features[kind][g]) for g in ['target_validation','target_evaluation']}
    metrics=[];predictions=[];thresholds={}
    changing={g:np.sqrt(np.mean(np.diff(x[g][:,:,[0,2,3,4,5]],axis=1)**2,axis=2)).max(1) for g in GROUPS}
    quiet={g:np.ptp(x[g][:,:,1],axis=1) for g in GROUPS}
    thresholds['operation_changing']=float(np.quantile(changing['target_train'],.75))
    thresholds['torque_quiet']=float(np.quantile(quiet['target_train'],.5))
    for kind in variants+['persistence']:
        for g in ['target_validation','target_evaluation']:
            m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            pred=np.expm1(data[g+'_current_log_T']) if kind=='persistence' else decode(target_scores[kind][g],data[g+'_current_log_T'])
            truth=data[g+'_truth']
            for regime,mask in [('all',np.ones(len(pred),bool)),('operation_changing',changing[g]>thresholds['operation_changing']),('torque_quiet',quiet[g]<=thresholds['torque_quiet'])]:
                ix=np.flatnonzero(mask)
                metrics.append(dict(model=kind,group=g,regime=regime,n=len(ix),days=int(m.day.iloc[ix].nunique()),
                    MAE=float(abs(pred[ix]-truth[ix]).mean()),zero_labels=int((truth[ix]==0).sum())))
            for i in range(len(pred)):
                predictions.append(dict(model=kind,group=g,array_row=i,day=m.day.iloc[i],truth=float(truth[i]),prediction=float(pred[i]),
                    operation_changing=bool(changing[g][i]>thresholds['operation_changing']),torque_quiet=bool(quiet[g][i]<=thresholds['torque_quiet'])))
    met=pd.DataFrame(metrics);pr=pd.DataFrame(predictions);comparisons=[];rng=np.random.default_rng(42)
    refs=['target_full','full_source_inertia','full_source_load']+[f'full_source_null_{s}' for s in NULL_SEEDS]
    for g,part in pr.groupby('group'):
        for regime in ['all','operation_changing','torque_quiet']:
            pp=part if regime=='all' else part[part[regime]]
            piv=pp.pivot(index=['array_row','day'],columns='model',values='prediction')
            truth=pp.drop_duplicates('array_row').set_index(['array_row','day']).truth.reindex(piv.index)
            e=piv.sub(truth,axis=0).abs();byday=e.groupby(level='day').agg(['sum','count'])
            days=e.index.get_level_values('day').unique()
            for ref in refs:
                gains=[]
                for _ in range(1000):
                    ids=rng.integers(0,len(byday),len(byday));samp=byday.iloc[ids]
                    aerr=samp[('full_source_operations','sum')].sum()/samp[('full_source_operations','count')].sum()
                    berr=samp[(ref,'sum')].sum()/samp[(ref,'count')].sum()
                    gains.append(100*(1-aerr/berr))
                comparisons.append(dict(group=g,regime=regime,reference=ref,n=len(e),days=len(days),
                    aligned_MAE=float(e.full_source_operations.mean()),reference_MAE=float(e[ref].mean()),
                    gain_percent=float(100*(1-e.full_source_operations.mean()/e[ref].mean())),
                    low=float(np.quantile(gains,.025)),high=float(np.quantile(gains,.975)),
                    winning_days=int((e.groupby(level='day').mean().full_source_operations<e.groupby(level='day').mean()[ref]).sum())))
    # Classic2x2 transfer interaction, raw MAE reductions; same target full
    # and inertia probes serve as no-source controls.
    factorial=[]
    for (g,regime),t in met.groupby(['group','regime']):
        t=t.set_index('model').MAE
        fullgain=float(t.target_full-t.full_source_operations)
        inertgain=float(t.target_inertia-t.transfer_inertia)
        factorial.append(dict(group=g,regime=regime,full_transfer_MAE_reduction=fullgain,
            inertia_transfer_MAE_reduction=inertgain,operation_transfer_interaction=fullgain-inertgain))
    for name,table in [('metrics',met),('predictions',pr),('comparisons',pd.DataFrame(comparisons)),
                       ('source_prior_metrics',pd.DataFrame(source_metrics)),('conditional_donors',pd.DataFrame(donors)),
                       ('factorial_interaction',pd.DataFrame(factorial))]:table.to_csv(DEST/(name+'.csv'),index=False)
    (DEST/'regime_thresholds.json').write_text(json.dumps(thresholds,indent=2),encoding='utf-8')
    assert all(digest(OUT.parent/p)==h for p,h in hashes.items()) and digest(protocol_path)==protocol_hash
    assert pd.to_datetime(mf[mf.group.eq('source_train')].label_time).max()<pd.to_datetime(mf[mf.group.eq('target_validation')].history_start).min()
    assert len(pr[pr.model.eq('persistence')])==4000
    result=dict(status='passed',new_neural_fits=0,diagnostic_source_fits=len(source_variants),diagnostic_target_fits=len(variants),
        total_diagnostic_fits=fit_count,original_stop_labels_retained=True,input_hashes_unchanged=True,
        protocol_sha256=protocol_hash,independent_final_test=False)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(met[met.regime.eq('all')].to_string(index=False));print(pd.DataFrame(factorial).to_string(index=False));print(result,flush=True)


if __name__=='__main__':main()
