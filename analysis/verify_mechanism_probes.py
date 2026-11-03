"""Verify fixed-data mechanism probes and summarize paired optimizer seeds."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from probe_memory_mechanisms import DEST, SOURCE, KINDS, SEEDS, variant


def main():
    cfg=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for name,digest in cfg['source_hashes'].items():
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==digest
    donors=pd.read_csv(DEST/'wrong_source_manifest.csv',parse_dates=['query_time','donor_maturity'])
    assert donors.donor_maturity.le(donors.query_time).all()
    assert donors.separation_m.ge(100).all()
    mf=pd.read_csv(DEST/'query_manifest.csv')
    kept=mf[mf.probe_included]
    assert kept.groupby('split').size().to_dict()==cfg['split_counts']
    metrics=pd.read_csv(DEST/'metrics.csv');pred=pd.read_csv(DEST/'predictions.csv')
    for r in metrics.itertuples():
        p=pred[pred.family.eq(r.family)&pred.model.eq(r.model)&pred.seed.eq(r.seed)&pred.split.eq(r.split)]
        err=p[f'{r.target}_pred']-p[f'{r.target}_true']
        assert len(p)==r.n
        assert np.isclose(err.abs().mean(),r.MAE,rtol=1e-6)
        assert np.isclose(np.sqrt(np.mean(err**2)),r.RMSE,rtol=1e-6)
        b=pred[pred.family.eq('baseline')&pred.split.eq(r.split)]
        be=(b[f'{r.target}_pred']-b[f'{r.target}_true']).abs().mean()
        assert np.isclose(100*(1-err.abs().mean()/be),r.skill_percent,atol=1e-5)
        assert set(p.query_index)==set(kept[kept.split.eq(r.split)].index)
    runs=pd.read_csv(DEST/'runs.csv')
    assert len(runs)==len(KINDS)*len(SEEDS)
    assert runs.parameters_with_gradient.sub(7140).abs().le(10).all()
    raw=dict(np.load(SOURCE/'development_dataset.npz'))
    n=len(mf);recent=np.full(n,-1,dtype=int);random_donor=recent.copy()
    for r in donors.itertuples():
        (recent if r.policy=='recent' else random_donor)[r.query_index]=r.donor_index
    base=variant(raw,'correct_source_memory',recent,random_donor)
    for kind in KINDS:
        a=variant(raw,kind,recent,random_donor)
        for key in ['history','memory_y','memory_history','memory_mask','y']:
            assert torch.equal(a[key],base[key]),f'{kind} unexpectedly changed {key}'
        if kind=='source_loads_memory':
            for key in ['source','memory_source']:
                assert not a[key][...,[2,3]].any()
                assert torch.equal(a[key][...,[0,1]],base[key][...,[0,1]])
        if kind=='source_state_memory':
            for key in ['source','memory_source']:
                assert not a[key][...,[0,1]].any()
                assert torch.equal(a[key][...,[2,3]],base[key][...,[2,3]])
        if kind.startswith('wrong_source_'):assert torch.equal(a['memory_source'],base['memory_source'])
    comparison=[]
    neural=metrics[metrics.family.eq('neural')]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=neural[neural.split.eq(split)&neural.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for reference in ['self_memory','correct_source_memory']:
                for other in KINDS:
                    if other==reference:continue
                    improvement=100*(1-t[other]/t[reference])
                    comparison.append(dict(split=split,target=target,reference=reference,model=other,
                                           mean_seed_improvement_percent=improvement.mean(),
                                           mean_MAE_ratio_improvement_percent=100*(1-t[other].mean()/t[reference].mean()),
                                           winning_seeds=int(improvement.gt(0).sum()),seeds=len(t)))
    pd.DataFrame(comparison).to_csv(DEST/'paired_probe_comparisons.csv',index=False)
    result=dict(status='passed',metric_rows_recomputed=len(metrics),donor_references_checked=len(donors),
                trained_models=len(runs),source_hashes_unchanged=True,
                checks=['identical query set for every model','causal >=100m donor availability','fixed labels and history',
                        'intended source-channel removal','gradient capacity budget','MAE RMSE skill recomputation'],
                limitations='Probe associations do not establish geological causation or final unseen generalization')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
