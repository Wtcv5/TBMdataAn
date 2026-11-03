"""Independent numeric and semantic checks of state-reading experiments."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_state_reading import DEST, SOURCE, PROBES, OUT, KINDS, SEEDS, StateReading, masked_channels


def main():
    torch.set_num_threads(2)
    cfg=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for name,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(PROBES/'query_manifest.csv');metrics=pd.read_csv(DEST/'metrics.csv');pred=pd.read_csv(DEST/'predictions.csv')
    oldp=pd.read_csv(PROBES/'predictions.csv')
    for r in metrics.itertuples():
        p=pred[pred.model.eq(r.model)&pred.seed.eq(r.seed)&pred.split.eq(r.split)]
        e=p[f'{r.target}_pred']-p[f'{r.target}_true']
        assert len(p)==r.n
        assert set(p.query_index)==set(mf[mf.probe_included&mf.split.eq(r.split)].index)
        assert np.isclose(e.abs().mean(),r.MAE,rtol=1e-6)
        assert np.isclose(np.sqrt(np.mean(e**2)),r.RMSE,rtol=1e-6)
        bp=oldp[oldp.family.eq('baseline')&oldp.split.eq(r.split)]
        baseline=(bp[f'{r.target}_pred']-bp[f'{r.target}_true']).abs().mean()
        assert np.isclose(100*(1-e.abs().mean()/baseline),r.skill_percent,atol=1e-5)
    runs=pd.read_csv(DEST/'runs.csv')
    assert len(runs)==len(KINDS)*len(SEEDS)
    assert (runs.parameters_with_gradient.sub(7145).abs()/7145).lt(.01).all()
    raw=np.load(SOURCE/'development_dataset.npz')
    ix=np.flatnonzero(mf.probe_included&mf.split.eq('validation'))[:3]
    b={k:torch.tensor(raw[k][ix],dtype=torch.float32) for k in ['history','source','y']}
    diagnostics=[]
    for seed in SEEDS:
        model=StateReading('state_load_attention')
        model.load_state_dict(torch.load(DEST/'models'/f'state_load_attention_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        with torch.no_grad():
            z,w=model(b,True)
            modified={k:v.clone() for k,v in b.items()};modified['source'][...,:2]+=1
            _,w2=model(modified,True)
            assert torch.allclose(w,w2,atol=1e-7)
            modified={k:v.clone() for k,v in b.items()};modified['source'][...,2:4]+=1
            v1=model.value(masked_channels(b['source'],'load'));v2=model.value(masked_channels(modified['source'],'load'))
            assert torch.allclose(v1,v2,atol=1e-7)
            diagnostics.append(dict(seed=seed,mean_max_weight=float(w.max(-1).values.mean()),
                                    source_load_change_weight_delta=float((w-w2).abs().max())))
    pd.DataFrame(diagnostics).to_csv(DEST/'semantic_checks.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            m=metrics[metrics.split.eq(split)&metrics.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for other in KINDS:
                if other=='state_load_attention':continue
                ratio=100*(1-m.state_load_attention/m[other])
                comparisons.append(dict(split=split,target=target,comparator=other,
                                         primary_mean_MAE_ratio_improvement_percent=100*(1-m.state_load_attention.mean()/m[other].mean()),
                                         primary_seed_mean_improvement_percent=ratio.mean(),primary_winning_seeds=int(ratio.gt(0).sum()),seeds=len(ratio)))
    pd.DataFrame(comparisons).to_csv(DEST/'primary_comparisons.csv',index=False)
    result=dict(status='passed',metric_rows_recomputed=len(metrics),trained_models=len(runs),input_hashes_unchanged=True,
                checks=['same fixed query set','MAE RMSE skill recomputation','gradient parameter matching',
                        'source F/T cannot alter primary attention weights','source n/v cannot directly alter primary value encoding'],
                limitation='Semantic implementation checks do not imply performance benefit or physical causality')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
