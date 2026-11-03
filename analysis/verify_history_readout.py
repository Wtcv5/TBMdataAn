"""Independently check fixed-query historical-readout experiments."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_history_readout import SOURCE, DEST, OUT, Readout, KINDS, SEEDS


def main():
    torch.set_num_threads(2);cfg=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(SOURCE/'query_manifest.csv');raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'));hs=dict(np.load(SOURCE/'history_dataset.npz'))
    label=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'));ym=np.array(label['label_log_mean']);ys=np.array(label['label_log_std'])
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv');prior=pd.read_csv(SOURCE/'predictions.csv')
    assert len(runs)==15 and runs.origin.eq('trained_v1').sum()==10
    assert (runs.parameters_with_gradient.sub(7145).abs()/7145).lt(.01).all()
    assert not p.duplicated(['model','seed','split','query_index']).any()
    checked=0;mask_checks=0
    for kind in KINDS:
        for seed in SEEDS:
            model=Readout(kind);model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for split in ['validation','evaluation']:
                ix=np.flatnonzero(mf.long_history_included&mf.split.eq(split));b={'history':torch.tensor(hs['history_1800'][ix],dtype=torch.float32),'source':torch.tensor(raw['source'][ix],dtype=torch.float32)}
                with torch.no_grad():
                    if kind=='final_state':z=model(b).numpy()
                    else:
                        z,w=model(b,return_weights=True);z=z.numpy()
                        valid=b['history'][...,-1].bool()
                        assert torch.allclose(w.sum(-1),torch.ones(len(ix)),atol=1e-6)
                        assert w[~valid].eq(0).all()
                        if kind=='uniform_readout':assert torch.allclose(w,valid.to(w.dtype)/valid.sum(-1,keepdim=True),atol=1e-7)
                        mask_checks+=1
                decoded=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                g=p[p.model.eq(kind)&p.seed.eq(seed)&p.split.eq(split)].set_index('query_index')
                assert set(g.index)==set(ix);g=g.loc[ix]
                assert np.allclose(decoded,g[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                assert np.allclose(g[['F_true','T_true']],np.expm1(raw['y'][ix]*ys+ym))
                if kind=='final_state':
                    old=prior[prior.model.eq('long_128')&prior.seed.eq(seed)&prior.split.eq(split)].set_index('query_index').loc[ix]
                    assert np.allclose(g[['F_pred','T_pred']],old[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                for j,target in enumerate(['F','T']):
                    e=g[target+'_pred']-g[target+'_true'];r=m[m.model.eq(kind)&m.seed.eq(seed)&m.split.eq(split)&m.target.eq(target)].iloc[0]
                    baseline=np.abs(raw['persistence'][ix,j]-g[target+'_true'].to_numpy()).mean()
                    assert len(g)==r.n and np.isclose(e.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE)
                    assert np.isclose(100*(1-e.abs().mean()/baseline),r.skill_percent)
                    checked+=1
    comparisons=pd.read_csv(DEST/'comparisons.csv');passes=[]
    for r in comparisons.itertuples():
        t=m[m.split.eq(r.split)&m.target.eq(r.target)].pivot(index='seed',columns='model',values='MAE')
        gain=100*(1-t.learned_readout.mean()/t[r.reference].mean());wins=int(t.learned_readout.lt(t[r.reference]).sum())
        assert np.isclose(gain,r.improvement_percent) and wins==r.winning_seeds
        assert bool(r.passes)==bool(gain>0 and wins>=3)
        if r.target=='T':passes.append(bool(r.passes))
    result=dict(status='passed',metrics_recomputed=checked,all_checkpoint_predictions_recomputed=True,
                readout_mask_checks=mask_checks,reused_baseline_predictions_match=True,
                input_hashes_unchanged=True,same_queries_and_inputs=True,continue_history_readout_route=bool(all(passes)))
    done=json.loads((DEST/'run_complete.json').read_text(encoding='utf-8'))
    assert done['continue_history_readout_route']==result['continue_history_readout_route']
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
