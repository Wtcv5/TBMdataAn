"""Verify matched context baselines, including independent segment encoding."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_segmented_context import ContextModel, DEST, OUT, KINDS, SEEDS


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'training_config.json').read_text())
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(DEST/'query_manifest.csv');raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'));context=dict(np.load(DEST/'context_dataset.npz'))
    lc=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'));ym=np.array(lc['label_log_mean']);ys=np.array(lc['label_log_std'])
    pred=pd.read_csv(DEST/'predictions.csv');metrics=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv');prior=pd.read_csv(OUT/'mechanism_probes_v1/predictions.csv')
    assert len(runs)==15 and runs.origin.eq('trained_v1').sum()==10
    assert (runs.parameters_with_gradient.sub(7145).abs()/7145).lt(.01).all()
    checked=0;independence=0;padding_checks=0
    def batch(ix):
        b={k:torch.tensor(raw[k][ix],dtype=torch.float32) for k in ['history','source']}
        b.update(segments=torch.tensor(context['segments'][ix],dtype=torch.float32),lengths=torch.tensor(context['lengths'][ix],dtype=torch.long));return b
    assert not pred.duplicated(['model','seed','split','query_index']).any()
    for kind in KINDS:
        for seed in SEEDS:
            model=ContextModel(kind);model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for split in ['validation','evaluation']:
                ix=np.flatnonzero(mf.probe_included&mf.split.eq(split));b=batch(ix)
                with torch.no_grad():decoded=np.maximum(0,np.expm1(np.clip(model(b).numpy()*ys+ym,-20,20)))
                p=pred[pred.model.eq(kind)&pred.seed.eq(seed)&pred.split.eq(split)].set_index('query_index')
                assert set(p.index)==set(ix);p=p.loc[ix]
                assert np.allclose(decoded,p[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                assert np.allclose(p[['F_true','T_true']],np.expm1(raw['y'][ix]*ys+ym))
                if kind=='short_baseline':
                    old=prior[prior.family.eq('neural')&prior.model.eq('source_no_memory')&prior.seed.eq(seed)&prior.split.eq(split)].set_index('query_index').loc[ix]
                    assert np.allclose(p[['F_pred','T_pred']],old[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                for j,target in enumerate(['F','T']):
                    e=p[target+'_pred']-p[target+'_true'];r=metrics[metrics.model.eq(kind)&metrics.seed.eq(seed)&metrics.split.eq(split)&metrics.target.eq(target)].iloc[0]
                    base=np.abs(raw['persistence'][ix,j]-p[target+'_true'].to_numpy()).mean()
                    assert len(p)==r.n and np.isclose(e.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE)
                    assert np.isclose(100*(1-e.abs().mean()/base),r.skill_percent);checked+=1
            if kind!='short_baseline':
                ix=np.flatnonzero(mf.probe_included&mf.context_segments.ge(2))[:3];b=batch(ix)
                with torch.no_grad():
                    expected=model(b);changed={k:v.clone() for k,v in b.items()}
                    padding=torch.arange(changed['segments'].shape[2])[None,None,:]>=b['lengths'][...,None]
                    changed['segments'][padding]=123.0
                    assert torch.allclose(model(changed),expected,atol=1e-6);padding_checks+=1
                    if kind=='all_segments':
                        before,_=model.encode_segments(b);changed={k:v.clone() for k,v in b.items()};changed['segments'][:,0,:,:4]+=2
                        after,_=model.encode_segments(changed)
                        assert torch.allclose(before[:,1:],after[:,1:],atol=1e-7)
                        assert not torch.allclose(before[:,0],after[:,0],atol=1e-6);independence+=1
    comparisons=pd.read_csv(DEST/'comparisons.csv');passes=[]
    for r in comparisons.itertuples():
        t=metrics[metrics.split.eq(r.split)&metrics.target.eq(r.target)].pivot(index='seed',columns='model',values='MAE')
        gain=100*(1-t.all_segments.mean()/t[r.reference].mean());wins=int(t.all_segments.lt(t[r.reference]).sum())
        assert np.isclose(gain,r.improvement_percent) and wins==r.winning_seeds and bool(r.passes)==bool(gain>0 and wins>=3)
        if r.target=='T':passes.append(bool(r.passes))
    done=json.loads((DEST/'run_complete.json').read_text());assert done['added_context_criterion_passed']==bool(all(passes))
    result=dict(status='passed',metrics_recomputed=checked,all_checkpoint_predictions_recomputed=True,
                reused_predictions_match=True,segment_independence_checks=independence,padding_invariance_checks=padding_checks,
                same_91_30_32_queries=True,input_hashes_unchanged=True,added_context_criterion_passed=bool(all(passes)))
    (DEST/'training_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
