"""Reconcile training-only relevance selection and all response checkpoints."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from prepare_source_relevance import DEST, BASE, OUT, DomainModel, trajectory, folds
from train_source_relevance import KINDS
from train_response_transfer import ResponseModel, SEEDS


def main():
    torch.set_num_threads(2);raw=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    select=json.loads((DEST/'selection_complete.json').read_text());protocol=json.loads((DEST/'training_protocol.json').read_text())
    for path,digest in select['input_hashes'].items():assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==digest
    for path,digest in protocol['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    a=dict(np.load(DEST/'selection.npz'));mf=pd.read_csv(BASE/'manifest.csv',parse_dates=['query_time','label_time'])
    sm=mf[mf.group.eq('source_train')].sort_values('array_row');tm=mf[mf.group.eq('target_train')].sort_values('array_row')
    sx=trajectory(raw['source_train_x']);tx=trajectory(raw['target_train_x']);sf=folds(sm.day.to_numpy());tf=folds(tm.day.to_numpy());scores=np.zeros(len(sx))
    assert np.array_equal(sf,a['source_folds']) and np.array_equal(tf,a['target_folds'])
    for fold in range(3):
        c=torch.load(DEST/'selector_models'/f'fold_{fold}.pt',weights_only=True);pool=np.r_[sx[sf!=fold],tx[tf!=fold]]
        assert np.allclose(c['mean'].numpy(),pool.mean(0)) and np.allclose(c['std'].numpy(),np.maximum(pool.std(0),.05))
        model=DomainModel();model.load_state_dict(c['state_dict']);model.eval();assert sum(p.numel() for p in model.parameters())==417
        with torch.no_grad():scores[sf==fold]=model(torch.tensor((sx[sf==fold]-c['mean'].numpy())/c['std'].numpy())).numpy()
    assert np.allclose(scores,a['relevance'])
    days=sm.day.to_numpy();quotas=[]
    for name,score in [('relevant',a['relevance']),('random',a['random_scores']),('shuffled',a['shuffled_scores'])]:
        ix=a[name];assert len(ix)==1000 and len(set(ix))==1000
        quota=pd.Series(days[ix]).value_counts().sort_index();quotas.append(quota)
        for day,count in quota.items():
            candidates=np.flatnonzero(days==day);expected=candidates[np.argsort(-score[candidates],kind='stable')[:count]]
            assert set(ix[days[ix]==day])==set(expected)
    assert all(q.equals(quotas[0]) for q in quotas[1:])
    for day in set(days):assert np.array_equal(np.sort(a['shuffled_scores'][days==day]),np.sort(a['relevance'][days==day]))
    assert sm.label_time.max()<mf[mf.group.eq('target_validation')].query_time.min()
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv');previous=pd.read_csv(BASE/'predictions.csv')
    assert len(runs)==40 and runs.origin.eq('trained').sum()==30
    assert not p.duplicated(['model','stage','seed','split','array_row']).any();checks=0
    for kind in KINDS:
        for stage in ['source_only','target_adapted']:
            for seed in SEEDS:
                model=ResponseModel();model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{stage}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
                assert sum(param.numel() for param in model.parameters())==3209
                for split in ['validation','evaluation']:
                    group='target_'+split;x=torch.tensor(raw[group+'_x'],dtype=torch.float32)
                    with torch.no_grad():z=np.concatenate([model(x[j:j+512]).numpy() for j in range(0,len(x),512)])
                    decoded=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))
                    g=p[p.model.eq(kind)&p.stage.eq(stage)&p.seed.eq(seed)&p.split.eq(split)].sort_values('array_row')
                    assert np.array_equal(g.array_row,np.arange(len(x))) and np.allclose(g.prediction,decoded,rtol=1e-6,atol=1e-3) and np.allclose(g.truth,raw[group+'_truth'])
                    if kind=='full_source' and stage=='target_adapted':
                        old=previous[previous.model.eq('transfer_full')&previous.seed.eq(seed)&previous.split.eq(split)].sort_values('array_row');assert np.allclose(g.prediction,old.prediction,rtol=1e-6,atol=1e-3)
                    e=g.prediction-g.truth;r=m[m.model.eq(kind)&m.stage.eq(stage)&m.seed.eq(seed)&m.split.eq(split)].iloc[0]
                    assert r.n==len(x) and np.isclose(abs(e).mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE) and np.isclose(100*(1-abs(e).mean()/(g.persistence-g.truth).abs().mean()),r.skill_percent);checks+=1
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        t=m[m.stage.eq(r.stage)&m.split.eq(r.split)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-t.relevant_source.mean()/t[r.reference].mean()),r.improvement_percent) and t.relevant_source.lt(t[r.reference]).sum()==r.winning_seeds
    result=dict(status='passed',selector_checkpoints_replayed=3,training_only_relevance=True,heldout_source_days_excluded_from_selector_fit=True,
                identical_source_day_quotas=True,selected_source_budget=1000,metric_rows_recomputed=checks,all40response_checkpoints_replayed=True,
                reused_full_source_predictions_match=True,input_hashes_unchanged=True,
                caveat='Forecast development results do not establish target-like states guarantee compatible responses')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
