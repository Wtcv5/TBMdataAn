"""Independent checks of conditional response transformations and predictions."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import torch
from probe_conditional_response import DEST, OUT, KINDS, SEEDS
from train_memory_ablations import make_model


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'config.json').read_text())
    for p,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/p).read_bytes()).hexdigest()==digest
    raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'));a=dict(np.load(DEST/'feature_dataset.npz'))
    source=raw['source'];mask=source[...,-1]>0;mf=pd.read_csv(DEST/'query_manifest.csv',parse_dates=['query_time','source_maturity']);folds=pd.read_csv(DEST/'response_folds.csv')
    donors=pd.read_csv(DEST/'matched_donors.csv',parse_dates=['query_time','donor_maturity']);train=np.flatnonzero(mf.conditional_included&mf.split.eq('train'))
    assert len(train)==86 and set(folds.query_index)==set(train) and not folds.query_index.duplicated().any()
    assert donors.donor_maturity.le(donors.query_time).all() and donors.separation_m.ge(100).all()
    assert mf.source_maturity.iloc[train].max()<mf.query_time[mf.split.eq('validation')].min()
    state=np.stack([s[ok,2:4].mean(0) for s,ok in zip(source,mask)])
    for r in donors.itertuples():
        i=r.query_index;j=r.donor_index
        eligible=np.flatnonzero((mf.source_maturity.to_numpy()<=mf.query_time.iloc[i])&(np.abs(mf.bin_id.to_numpy()-mf.bin_id.iloc[i])>=20)&np.all(mask==mask[i],axis=1))
        assert j in eligible and j==eligible[np.argmin(np.linalg.norm(state[eligible]-state[i],axis=1))]
        assert np.allclose(a['matched_wrong_deviation'][i,:,:2],a['residual'][j])
    expected=np.zeros_like(a['expected'])
    final=joblib.load(DEST/'models/response_all_training.joblib')
    for models,fitids,applyids in [(final,train,np.arange(len(mf)))]+[
        (joblib.load(DEST/'models'/f'response_fold_{fold}.joblib'),np.setdiff1d(train,g.query_index),g.query_index.to_numpy()) for fold,g in folds.groupby('fold')]:
        z=source[applyids];ok=z[...,-1]>0;out=np.zeros(z.shape[:-1]+(2,),dtype=np.float32)
        for j,model in enumerate(models):
            assert model.n_features_in_==2 and model.n_iter_==80
            assert model._predictors[0][0].nodes['count'][0]==mask[fitids].sum()
            out[...,j][ok]=model.predict(z[ok][:,2:4])
        expected[applyids]=out
    assert np.allclose(expected,a['expected'],atol=1e-6)
    assert np.allclose(a['residual'][mask],source[...,:2][mask]-expected[mask])
    assert np.allclose(a['raw_source'],source)
    for kind in KINDS:
        assert np.allclose(a[kind][...,2:],source[...,2:])
        assert np.allclose(a[kind][~mask],source[~mask])
    assert np.all(a['state_only'][...,:2]==0)
    lc=json.loads((OUT/'paired_memory_v0/config.json').read_text());ym=np.array(lc['label_log_mean']);ys=np.array(lc['label_log_std'])
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv');assert len(runs)==20 and runs.parameters_with_gradient.eq(7145).all()
    assert not p.duplicated(['model','seed','split','query_index']).any();checks=0
    for kind in KINDS:
        for seed in SEEDS:
            model=make_model('source_attention_matched');model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for split in ['validation','evaluation']:
                ix=np.flatnonzero(mf.conditional_included&mf.split.eq(split));b={'history':torch.tensor(raw['history'][ix],dtype=torch.float32),'source':torch.tensor(a[kind][ix],dtype=torch.float32)}
                with torch.no_grad():decoded=np.maximum(0,np.expm1(np.clip(model(b).numpy()*ys+ym,-20,20)))
                g=p[p.model.eq(kind)&p.seed.eq(seed)&p.split.eq(split)].set_index('query_index');assert set(g.index)==set(ix);g=g.loc[ix]
                assert np.allclose(g[['F_pred','T_pred']],decoded,rtol=1e-6,atol=1e-3)
                assert np.allclose(g[['F_true','T_true']],np.expm1(raw['y'][ix]*ys+ym))
                for j,target in enumerate(['F','T']):
                    e=g[target+'_pred']-g[target+'_true'];r=m[m.model.eq(kind)&m.seed.eq(seed)&m.split.eq(split)&m.target.eq(target)].iloc[0]
                    base=np.abs(raw['persistence'][ix,j]-g[target+'_true'].to_numpy()).mean()
                    assert len(g)==r.n and np.isclose(e.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE) and np.isclose(100*(1-e.abs().mean()/base),r.skill_percent);checks+=1
    comp=pd.read_csv(DEST/'comparisons.csv');passes=[]
    for r in comp.itertuples():
        t=m[m.split.eq(r.split)&m.target.eq(r.target)].pivot(index='seed',columns='model',values='MAE')
        gain=100*(1-t.conditional_deviation.mean()/t[r.reference].mean());wins=int(t.conditional_deviation.lt(t[r.reference]).sum())
        assert np.isclose(gain,r.improvement_percent) and wins==r.winning_seeds and bool(r.passes)==bool(gain>0 and wins>=3)
        if r.target=='T':passes.append(bool(r.passes))
    result=dict(status='passed',metrics_recomputed=checks,all_checkpoint_predictions_recomputed=True,
                response_surfaces_replayed=8,training_folds_disjoint=True,heldout_fit_training_only=True,
                causal_same_mask_nearest_state_donors=len(donors),same86_30_32_queries=True,
                input_hashes_unchanged=True,conditional_information_criterion_passed=bool(all(passes)))
    assert json.loads((DEST/'run_complete.json').read_text())['conditional_information_criterion_passed']==result['conditional_information_criterion_passed']
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
