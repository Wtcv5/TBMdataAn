"""Artifact and intervention checks for learned state/load interactions."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_state_interaction import DEST, SOURCE, PROBES, OUT, KINDS, SEEDS, Interaction


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for name,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(PROBES/'query_manifest.csv');p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv')
    bp=pd.read_csv(PROBES/'predictions.csv')
    for r in m.itertuples():
        q=p[p.model.eq(r.model)&p.seed.eq(r.seed)&p.split.eq(r.split)]
        e=q[f'{r.target}_pred']-q[f'{r.target}_true']
        assert len(q)==r.n
        assert set(q.query_index)==set(mf[mf.probe_included&mf.split.eq(r.split)].index)
        assert np.isclose(e.abs().mean(),r.MAE,rtol=1e-6)
        assert np.isclose(np.sqrt(np.mean(e**2)),r.RMSE,rtol=1e-6)
        base=bp[bp.family.eq('baseline')&bp.split.eq(r.split)]
        error=(base[f'{r.target}_pred']-base[f'{r.target}_true']).abs().mean()
        assert np.isclose(100*(1-e.abs().mean()/error),r.skill_percent,atol=1e-5)
    runs=pd.read_csv(DEST/'runs.csv')
    assert len(runs)==len(KINDS)*len(SEEDS)
    assert (runs.parameters_with_gradient.sub(7127).abs()/7127).lt(.01).all()
    donors=pd.read_csv(PROBES/'wrong_source_manifest.csv',parse_dates=['query_time','donor_maturity'])
    donor=donors[donors.policy.eq('random')]
    assert donor.donor_maturity.le(donor.query_time).all() and donor.separation_m.ge(100).all()
    raw=np.load(SOURCE/'development_dataset.npz');ix=np.flatnonzero(mf.probe_included&mf.split.eq('validation'))[:3]
    b={k:torch.tensor(raw[k][ix],dtype=torch.float32) for k in ['history','source','y']};b['context_source']=b['source'].clone()
    diagnostic=[]
    for seed in SEEDS:
        model=Interaction('conditional_film')
        model.load_state_dict(torch.load(DEST/'models'/f'conditional_film_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        with torch.no_grad():
            expected=model(b)
            changed={k:v.clone() for k,v in b.items()};changed['context_source']+=10
            assert torch.allclose(expected,model(changed),atol=1e-7)
            state=model.state(b['history'][...,[2,3,4,5]])[0][:,-1]
            ss=model.source_state(b['source'][...,[2,3,4,5]])
            gamma,beta=model.condition(torch.cat([state[:,None,:].expand(-1,5,-1),ss],-1)).chunk(2,-1)
            diagnostic.append(dict(seed=seed,gamma_abs_mean=float(gamma.abs().mean()),beta_abs_mean=float(beta.abs().mean())))
    pd.DataFrame(diagnostic).to_csv(DEST/'modulation_diagnostics.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            table=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for other in KINDS:
                if other=='conditional_film':continue
                skill=100*(1-table.conditional_film/table[other])
                comparisons.append(dict(split=split,target=target,comparator=other,
                                         primary_ratio_of_means_improvement=100*(1-table.conditional_film.mean()/table[other].mean()),
                                         primary_mean_seed_improvement=skill.mean(),winning_seeds=int(skill.gt(0).sum()),seeds=len(skill)))
    pd.DataFrame(comparisons).to_csv(DEST/'primary_comparisons.csv',index=False)
    result=dict(status='passed',metric_rows_recomputed=len(m),trained_models=len(runs),input_hashes_unchanged=True,
                checks=['same query sets','MAE RMSE skill recomputation','capacity matching','causal wrong-context donors',
                        'normal model ignores placebo context input'],
                limitation='Nonzero learned modulation does not prove beneficial or physical state/load calibration')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
