"""Replay conditional selection and every forecast checkpoint against stored outputs."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from prepare_conditional_source import DEST, MARGINAL, BASE, OUT, JointDomainModel, trajectory
from train_response_transfer import ResponseModel, SEEDS
from train_source_relevance import decode


def main():
    torch.set_num_threads(2)
    raw=dict(np.load(BASE/'dataset.npz'));a=dict(np.load(DEST/'selection.npz'));old=dict(np.load(MARGINAL/'selection.npz'))
    cfg=json.loads((BASE/'data_config.json').read_text())
    for filename in ['selection_complete.json','training_protocol.json']:
        for path,digest in json.loads((DEST/filename).read_text())['input_hashes'].items():
            assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(BASE/'manifest.csv',parse_dates=['query_time','label_time'])
    sm=mf[mf.group.eq('source_train')].sort_values('array_row');tm=mf[mf.group.eq('target_train')].sort_values('array_row')
    sx=trajectory(raw['source_train_x']);tx=trajectory(raw['target_train_x']);sf=old['source_folds'];tf=old['target_folds'];perm=a['target_permutation']
    assert len(tx)==100 and np.array_equal(np.sort(perm),np.arange(100)) and np.array_equal(tf[perm],tf)
    days=sm.day.to_numpy();quota=pd.Series(days[old['relevant']]).value_counts().sort_index()
    for kind in ['conditional','permuted_target_response']:
        ty=raw['target_train_y'] if kind=='conditional' else raw['target_train_y'][perm]
        s=np.c_[sx,raw['source_train_y']].astype(np.float32);t=np.c_[tx,ty].astype(np.float32);scores=np.zeros(len(s))
        for fold in range(3):
            c=torch.load(DEST/'selector_models'/f'{kind}_{fold}.pt',weights_only=True);pool=np.r_[s[sf!=fold],t[tf!=fold]]
            assert np.allclose(c['mean'].numpy(),pool.mean(0)) and np.allclose(c['std'].numpy(),np.maximum(pool.std(0),.05))
            model=JointDomainModel();model.load_state_dict(c['state_dict']);model.eval()
            assert sum(p.numel() for p in model.parameters())==433
            with torch.no_grad():scores[sf==fold]=model(torch.tensor((s[sf==fold]-c['mean'].numpy())/c['std'].numpy())).numpy()
        assert np.allclose(scores,a[kind+'_joint']) and np.allclose(scores-old['relevance'],a[kind+'_score'])
        ix=a[kind+'_indices'];assert len(ix)==1000 and len(set(ix))==1000
        assert pd.Series(days[ix]).value_counts().sort_index().equals(quota)
        for day,count in quota.items():
            candidates=np.flatnonzero(days==day);expected=candidates[np.argsort(-a[kind+'_score'][candidates],kind='stable')[:count]]
            assert set(ix[days[ix]==day])==set(expected)
    assert sm.label_time.max()<mf[mf.group.eq('target_validation')].query_time.min()
    assert tm.label_time.max()<mf[mf.group.eq('target_validation')].query_time.min()
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');previous=pd.read_csv(MARGINAL/'predictions.csv')
    assert len(m)==120 and len(pd.read_csv(DEST/'runs.csv'))==20
    assert not p.duplicated(['model','stage','seed','split','array_row']).any();checks=0
    for kind in m.model.unique():
        root=DEST if kind in ['conditional_source','permuted_target_response'] else MARGINAL
        for stage in ['source_only','target_adapted']:
            for seed in SEEDS:
                model=ResponseModel();model.load_state_dict(torch.load(root/'models'/f'{kind}_{stage}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
                for split in ['validation','evaluation']:
                    decoded=decode(model,raw,cfg,split)
                    g=p[p.model.eq(kind)&p.stage.eq(stage)&p.seed.eq(seed)&p.split.eq(split)].sort_values('array_row')
                    assert np.array_equal(g.array_row,np.arange(len(decoded))) and np.allclose(g.prediction,decoded,rtol=1e-6,atol=1e-3)
                    assert np.allclose(g.truth,raw['target_'+split+'_truth'])
                    if root==MARGINAL:
                        oldp=previous[previous.model.eq(kind)&previous.stage.eq(stage)&previous.seed.eq(seed)&previous.split.eq(split)].sort_values('array_row')
                        assert np.allclose(g.prediction,oldp.prediction)
                    e=g.prediction-g.truth;r=m[m.model.eq(kind)&m.stage.eq(stage)&m.seed.eq(seed)&m.split.eq(split)].iloc[0]
                    assert r.n==len(g) and np.isclose(abs(e).mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE)
                    assert np.isclose(100*(1-abs(e).mean()/(g.persistence-g.truth).abs().mean()),r.skill_percent);checks+=1
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        t=m[m.stage.eq(r.stage)&m.split.eq(r.split)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-t.conditional_source.mean()/t[r.reference].mean()),r.improvement_percent)
        assert t.conditional_source.lt(t[r.reference]).sum()==r.winning_seeds
    result=dict(status='passed',selector_checkpoints_replayed=6,response_checkpoints_replayed=60,metrics_recomputed=checks,
                target_training_labels=100,target_validation_labels_for_forecast_stopping=1000,identical_source_day_quotas=True,
                permutation_preserves_fold=True,input_hashes_unchanged=True,
                caveat='Selector folds exclude scoring days from gradient updates, but use those training-only days for early stopping; not a fully nested out-of-fold density-ratio evaluation.')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
