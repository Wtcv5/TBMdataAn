"""Verify target-only isolation, metrics and temporal-block sensitivity."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from audit_twin_value import DEST, OUT, KINDS, SEEDS, new_model, features


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'config.json').read_text())
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'));lc=json.loads((OUT/'paired_memory_v0/config.json').read_text());ym=np.array(lc['label_log_mean']);ys=np.array(lc['label_log_std'])
    mf=pd.read_csv(DEST/'query_manifest.csv');donors=pd.read_csv(OUT/'mechanism_probes_v1/wrong_source_manifest.csv',parse_dates=['query_time','donor_maturity']);donor=np.zeros(len(mf),dtype=int)
    for r in donors[donors.policy.eq('random')].itertuples():
        assert r.donor_maturity<=r.query_time and r.separation_m>=100;donor[r.query_index]=r.donor_index
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv');prior=pd.read_csv(OUT/'mechanism_probes_v1/predictions.csv')
    assert len(runs)==20 and runs.origin.eq('trained_v1').sum()==15 and runs.origin.eq('reused_strong_baseline').sum()==5
    assert runs.parameters_with_gradient.sub(7145).abs().le(10).all()
    assert not p.duplicated(['model','seed','split','query_index']).any()
    checks=0;isolation=0
    for kind in KINDS:
        a=features(raw,kind,donor)
        if kind=='self_attention':
            for i in range(len(mf)):
                local=a['source'][i][a['source'][i,:,-1]>0].numpy();h=raw['history'][i];h=h[h[:,-1]>0]
                assert len(local)<=5 and all(any(np.array_equal(point,v) for v in h) for point in local)
            changed={k:v.copy() for k,v in raw.items()};changed['source']+=100
            assert torch.equal(features(changed,kind,donor)['source'],a['source'])
        for seed in SEEDS:
            model=new_model(kind);model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for split in ['validation','evaluation']:
                ix=np.flatnonzero(mf.probe_included&mf.split.eq(split));b={k:v[ix] for k,v in a.items()}
                with torch.no_grad():decoded=np.maximum(0,np.expm1(np.clip(model(b).numpy()*ys+ym,-20,20)))
                g=p[p.model.eq(kind)&p.seed.eq(seed)&p.split.eq(split)].set_index('query_index');assert set(g.index)==set(ix);g=g.loc[ix]
                assert np.allclose(decoded,g[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                assert np.allclose(g[['F_true','T_true']],np.expm1(raw['y'][ix]*ys+ym))
                if kind=='self_mlp':
                    altered={k:v.clone() for k,v in b.items()};altered['source']+=100
                    with torch.no_grad():assert torch.equal(model(altered),model(b))
                    isolation+=1
                if kind=='twin_attention':
                    old=prior[prior.family.eq('neural')&prior.model.eq('source_no_memory')&prior.seed.eq(seed)&prior.split.eq(split)].set_index('query_index').loc[ix]
                    assert np.allclose(g[['F_pred','T_pred']],old[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                for j,target in enumerate(['F','T']):
                    e=g[target+'_pred']-g[target+'_true'];r=m[m.model.eq(kind)&m.seed.eq(seed)&m.split.eq(split)&m.target.eq(target)].iloc[0];base=np.abs(raw['persistence'][ix,j]-g[target+'_true'].to_numpy()).mean()
                    assert len(g)==r.n and np.isclose(e.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE) and np.isclose(100*(1-e.abs().mean()/base),r.skill_percent);checks+=1
    comp=pd.read_csv(DEST/'comparisons.csv');decisions=[];blocks=[]
    for r in comp.itertuples():
        t=m[m.split.eq(r.split)&m.target.eq(r.target)].pivot(index='seed',columns='model',values='MAE');gain=100*(1-t.twin_attention.mean()/t[r.reference].mean());wins=int(t.twin_attention.lt(t[r.reference]).sum())
        assert np.isclose(gain,r.improvement_percent) and wins==r.winning_seeds and bool(r.passes)==bool(gain>0 and wins>=3)
        if r.target=='T':decisions.append(bool(r.passes))
        group=p[p.split.eq(r.split)].copy();group['error']=(group[r.target+'_pred']-group[r.target+'_true']).abs()
        e=group.groupby(['query_index','model']).error.mean().unstack('model');indices=np.flatnonzero(mf.probe_included&mf.split.eq(r.split))
        for j,part in enumerate(np.array_split(indices,4),1):
            kept=e.loc[np.setdiff1d(indices,part)]
            blocks.append(dict(split=r.split,target=r.target,reference=r.reference,removed_time_block=j,n=len(kept),improvement_percent=100*(1-kept.twin_attention.mean()/kept[r.reference].mean())))
    pd.DataFrame(blocks).to_csv(DEST/'block_removal_sensitivity.csv',index=False)
    result=dict(status='passed',metrics_recomputed=checks,all_checkpoint_predictions_recomputed=True,
                target_only_source_isolation_checks=isolation,self_attention_points_all_from_target_history=True,
                causal_wrong_source=True,matched_capacity=True,input_hashes_unchanged=True,
                current_twin_mainline_supported=bool(all(decisions)))
    assert json.loads((DEST/'run_complete.json').read_text())['current_twin_mainline_supported']==result['current_twin_mainline_supported']
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
