"""Check learned loss weights, uniform-loss equivalence, and all predictions."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_weighted_response import DEST, CONDITIONAL, MARGINAL, BASE, OUT, weights, fit_weighted
from train_response_transfer import ResponseModel, fit, seed_all, SEEDS
from train_source_relevance import decode


def main():
    torch.set_num_threads(2);raw=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());a=np.load(DEST/'weights.npz')
    c=np.load(CONDITIONAL/'selection.npz');m=np.load(MARGINAL/'selection.npz')
    for kind,score in [('conditional_weight',c['conditional_score']),('marginal_weight',m['relevance']),('permuted_response_weight',c['permuted_target_response_score'])]:
        assert np.allclose(a[kind],weights(score)) and len(a[kind])==5000 and (a[kind]>0).all() and np.isclose(a[kind].mean(),1)
    for path,digest in json.loads((DEST/'training_protocol.json').read_text())['input_hashes'].items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    # A uniform-weight run must reproduce the established unweighted optimizer.
    x=torch.tensor(raw['source_train_x'][:256]);y=torch.tensor(raw['source_train_y'][:256]);vx=torch.tensor(raw['source_validation_x'][:128]);vy=torch.tensor(raw['source_validation_y'][:128])
    seed_all(42);left,ll,lb=fit_weighted(ResponseModel(),x,y,torch.ones(len(y)),vx,vy)
    seed_all(42);right,rl,rb,_=fit(ResponseModel(),x,y,vx,vy,60,10,.001,128,False)
    assert lb==rb and len(ll)==len(rl)
    assert all(torch.equal(v,right.state_dict()[k]) for k,v in left.state_dict().items())
    p=pd.read_csv(DEST/'predictions.csv');metrics=pd.read_csv(DEST/'metrics.csv');assert len(metrics)==100
    assert not p.duplicated(['model','stage','seed','split','array_row']).any();checks=0
    for kind in metrics.model.unique():
        root=MARGINAL if kind=='full_source' else CONDITIONAL if kind=='conditional_source' else DEST
        for stage in ['source_only','target_adapted']:
            for seed in SEEDS:
                model=ResponseModel();model.load_state_dict(torch.load(root/'models'/f'{kind}_{stage}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
                for split in ['validation','evaluation']:
                    pred=decode(model,raw,cfg,split);g=p[p.model.eq(kind)&p.stage.eq(stage)&p.seed.eq(seed)&p.split.eq(split)].sort_values('array_row')
                    assert np.array_equal(g.array_row,np.arange(len(pred))) and np.allclose(g.prediction,pred,rtol=1e-6,atol=1e-3)
                    assert np.allclose(g.truth,raw['target_'+split+'_truth']) and np.allclose(g.persistence,np.expm1(raw['target_'+split+'_current_log_T']))
                    e=g.prediction-g.truth;r=metrics[metrics.model.eq(kind)&metrics.stage.eq(stage)&metrics.seed.eq(seed)&metrics.split.eq(split)].iloc[0]
                    assert r.n==len(g) and np.isclose(abs(e).mean(),r.MAE) and np.isclose(np.sqrt((e*e).mean()),r.RMSE)
                    assert np.isclose(100*(1-abs(e).mean()/(g.persistence-g.truth).abs().mean()),r.skill_percent);checks+=1
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        t=metrics[metrics.stage.eq(r.stage)&metrics.split.eq(r.split)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-t.conditional_weight.mean()/t[r.reference].mean()),r.improvement_percent) and t.conditional_weight.lt(t[r.reference]).sum()==r.winning_seeds
    result=dict(status='passed',response_checkpoints_replayed=50,metrics_recomputed=checks,positive_full_source_weights=True,uniform_weight_optimizer_exactly_matches_original=True,input_hashes_unchanged=True)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
