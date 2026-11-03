"""Non-neural scalar/LAD calibration of frozen direction-response components."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'direction_calibration_v1'
SEEDS=[42,43,44,45,46];NULLS=[401,402,403,404,405]
GROUPS=['target_train','target_validation','target_evaluation']


def lad(x,y):
    n,p=x.shape;c=np.r_[np.zeros(p),np.ones(n)]
    constraint=np.r_[np.c_[x,-np.eye(n)],np.c_[-x,-np.eye(n)]]
    result=linprog(c,A_ub=constraint,b_ub=np.r_[y,-y],bounds=[(None,None)]*p+[(0,None)]*n,method='highs')
    assert result.success,result.message
    coef=result.x[:p];assert np.isfinite(coef).all()
    return coef


def gain(d,residual):
    ok=np.abs(d)>np.finfo(float).eps
    assert ok.any()
    ratio=residual[ok]/d[ok];weight=abs(d[ok]);order=np.argsort(ratio,kind='stable')
    return float(ratio[order[np.searchsorted(np.cumsum(weight[order]),weight.sum()/2)]])


def decode(delta,current):return np.maximum(0,np.expm1(np.clip(delta+current,-20,20)))


def main():
    paths=[DEST/'frozen_components.npz',DEST/'protocol.json',Path(__file__)]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    a=dict(np.load(DEST/'frozen_components.npz'));fitrows=[];metrics=[];predictions=[];bootstrap=[];deletions=[];support=[];null_audit=[]
    for seed in SEEDS:
        m={g:a[f'{seed}_{g}_even'] for g in GROUPS};d={g:a[f'{seed}_{g}_direction'] for g in GROUPS};f={g:a[f'{seed}_{g}_source'] for g in GROUPS}
        train='target_train';y=a[train+'_y'];days=a[train+'_day'];unique=np.unique(days)
        alpha=gain(d[train],y-m[train]);offset=float(np.median(y-f[train]))
        dc=lad(np.c_[np.ones(len(y)),d[train]],y-m[train])
        oc=lad(np.c_[np.ones(len(y)),f[train]],y)
        ec=lad(np.c_[np.ones(len(y)),m[train]],y)
        fitted={'direction_gain':dict(alpha=alpha,beta=0.,parameters=1),
                'output_offset':dict(alpha=1.,beta=offset,parameters=1),
                'direction_affine':dict(alpha=float(dc[1]),beta=float(dc[0]),parameters=2),
                'output_affine':dict(alpha=float(oc[1]),beta=float(oc[0]),parameters=2),
                'even_affine':dict(alpha=float(ec[1]),beta=float(ec[0]),parameters=2)}
        signals={}
        for nullseed in NULLS:
            name=f'direction_null_{nullseed}';rng=np.random.default_rng(nullseed)
            signals[name]={g:rng.choice([-1.,1.],size=len(d[g]))*d[g] for g in GROUPS}
            assert all(np.array_equal(abs(signals[name][g]),abs(d[g])) for g in GROUPS)
            coef=lad(np.c_[np.ones(len(y)),signals[name][train]],y-m[train]);fitted[name]=dict(alpha=float(coef[1]),beta=float(coef[0]),parameters=2)
            null_audit.append(dict(seed=seed,null_seed=nullseed,train_direction_magnitude_preserved=True,
                reversed_fraction=float(np.mean(np.sign(signals[name][train])!=np.sign(d[train])))))
        for kind,coef in fitted.items():fitrows.append(dict(seed=seed,model=kind,**coef,training_rows=len(y),training_days=len(unique)))
        weight=abs(d[train]);support.append(dict(seed=seed,training_rows=len(y),training_days=len(unique),
            direction_std=float(d[train].std()),direction_RMS=float(np.sqrt(np.mean(d[train]**2))),
            direction_weight_ESS=float(weight.sum()**2/np.square(weight).sum()),maximum_weight_share=float(weight.max()/weight.sum()),
            two_parameter_condition=float(np.linalg.cond(np.c_[np.ones(len(y)),d[train]])),
            training_zero_labels=int((a[train+'_truth']==0).sum())))
        # All coefficient stability refits use training labels only.
        rng=np.random.default_rng(seed+9000)
        ids_by_day={day:np.flatnonzero(days==day) for day in unique}
        for b in range(1000):
            sampled=rng.choice(unique,len(unique),replace=True);ids=np.concatenate([ids_by_day[day] for day in sampled])
            bootgain=gain(d[train][ids],y[ids]-m[train][ids])
            row=dict(seed=seed,replicate=b,gain_alpha=bootgain,affine_alpha=np.nan,affine_beta=np.nan)
            if b<200:
                coef=lad(np.c_[np.ones(len(ids)),d[train][ids]],y[ids]-m[train][ids]);row.update(affine_alpha=float(coef[1]),affine_beta=float(coef[0]))
            bootstrap.append(row)
        for day in unique:
            ids=days!=day;coef=lad(np.c_[np.ones(ids.sum()),d[train][ids]],y[ids]-m[train][ids])
            deletions.append(dict(seed=seed,omitted_training_day=day,alpha=float(coef[1]),beta=float(coef[0]),remaining_n=int(ids.sum())))
        kinds=['source','even_only','persistence']+list(fitted)
        for g in GROUPS:
            truth=a[g+'_truth'];current=a[g+'_current_log_T'];target=a[g+'_y']
            for kind in kinds:
                if kind=='source':delta=f[g]
                elif kind=='even_only':delta=m[g]
                elif kind=='persistence':delta=np.zeros(len(target))
                else:
                    coef=fitted[kind];al=coef['alpha'];be=coef['beta']
                    if kind=='direction_gain' or kind=='direction_affine':delta=m[g]+be+al*d[g]
                    elif kind=='output_offset':delta=f[g]+be
                    elif kind=='output_affine':delta=be+al*f[g]
                    elif kind=='even_affine':delta=be+al*m[g]
                    else:delta=m[g]+be+al*signals[kind][g]
                pred=decode(delta,current);metrics.append(dict(seed=seed,model=kind,group=g,n=len(pred),days=len(np.unique(a[g+'_day'])),
                    MAE=float(abs(pred-truth).mean()),log_MAE=float(abs(delta-target).mean()),zero_labels=int((truth==0).sum())))
                if g!='target_train':
                    for i in range(len(pred)):predictions.append(dict(seed=seed,model=kind,group=g,array_row=i,day=a[g+'_day'][i],truth=float(truth[i]),prediction=float(pred[i])))
        print('source checkpoint',seed,'direction alpha/beta',dc.tolist(),flush=True)
    tables={'coefficients':fitrows,'metrics':metrics,'predictions':predictions,'coefficient_bootstrap':bootstrap,
            'training_day_deletion':deletions,'calibration_support':support,'null_audit':null_audit}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(DEST/(name+'.csv'),index=False)
    m=pd.DataFrame(metrics);summary=m.groupby(['model','group']).agg(MAE=('MAE','mean'),MAE_std=('MAE','std'),log_MAE=('log_MAE','mean')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (DEST/'fit_verification.json').write_text(json.dumps(dict(status='passed',new_neural_fits=0,new_source_fits=0,
        main_calibration_fits=len(fitrows),gain_bootstrap_refits=5000,affine_bootstrap_refits=1000,
        training_day_deletion_refits=len(deletions),training_labels_only=True,
        original_zero_labels_retained=True,input_hashes_unchanged=True,
        input_hashes=hashes),indent=2),encoding='utf-8')
    print(summary[summary.group.ne('target_train')].to_string(index=False),flush=True)


if __name__=='__main__':main()
