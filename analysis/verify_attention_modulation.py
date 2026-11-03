"""Independent checks for enhancements of the strong attention baseline."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_attention_modulation import DEST, SOURCE, PROBES, OUT, KINDS, SEEDS, AttentionModulation


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for name,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(PROBES/'query_manifest.csv');m=pd.read_csv(DEST/'metrics.csv');pred=pd.read_csv(DEST/'predictions.csv')
    old=pd.read_csv(PROBES/'predictions.csv')
    for r in m.itertuples():
        p=pred[pred.model.eq(r.model)&pred.seed.eq(r.seed)&pred.split.eq(r.split)]
        e=p[f'{r.target}_pred']-p[f'{r.target}_true']
        assert len(p)==r.n and set(p.query_index)==set(mf[mf.probe_included&mf.split.eq(r.split)].index)
        assert np.isclose(e.abs().mean(),r.MAE,rtol=1e-6)
        assert np.isclose(np.sqrt(np.mean(e**2)),r.RMSE,rtol=1e-6)
        b=old[old.family.eq('baseline')&old.split.eq(r.split)]
        baseline=(b[f'{r.target}_pred']-b[f'{r.target}_true']).abs().mean()
        assert np.isclose(100*(1-e.abs().mean()/baseline),r.skill_percent,atol=1e-5)
    runs=pd.read_csv(DEST/'runs.csv');assert len(runs)==len(KINDS)*len(SEEDS)
    assert (runs.parameters_with_gradient.sub(7145).abs()/7145).lt(.01).all()
    donor=pd.read_csv(PROBES/'wrong_source_manifest.csv',parse_dates=['query_time','donor_maturity'])
    assert donor.donor_maturity.le(donor.query_time).all() and donor.separation_m.ge(100).all()
    raw=np.load(SOURCE/'development_dataset.npz');ix=np.flatnonzero(mf.probe_included&mf.split.eq('validation'))[:3]
    b={k:torch.tensor(raw[k][ix],dtype=torch.float32) for k in ['history','source','y']};b['context_source']=b['source'].clone()
    for seed in SEEDS:
        model=AttentionModulation('attention_state_film')
        model.load_state_dict(torch.load(DEST/'models'/f'attention_state_film_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        with torch.no_grad():
            expected=model(b);changed={k:v.clone() for k,v in b.items()};changed['context_source']+=10
            assert torch.allclose(expected,model(changed),atol=1e-7)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            table=m[m.split.eq(split)&m.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for reference in ['attention_baseline','attention_state_film']:
                for other in KINDS:
                    if other==reference:continue
                    skill=100*(1-table[other]/table[reference])
                    comparisons.append(dict(split=split,target=target,reference=reference,model=other,
                                             ratio_of_means_improvement=100*(1-table[other].mean()/table[reference].mean()),
                                             mean_seed_improvement=skill.mean(),winning_seeds=int(skill.gt(0).sum()),seeds=len(skill)))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    result=dict(status='passed',metric_rows_recomputed=len(m),new_trained_models=int(runs.origin.eq('trained_v1').sum()),
                reused_models=int(runs.origin.eq('reused_strong_baseline').sum()),input_hashes_unchanged=True,
                checks=['same fixed query set','MAE RMSE skill recomputation','capacity matching','causal wrong context',
                        'normal enhancement ignores wrong-context placeholder','reused baseline predictions verified during training'],
                limitation='Developmental comparisons do not establish new independent generalization')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
