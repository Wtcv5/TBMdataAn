"""Recompute predictions and inspect older-input sensitivity of frozen GRUs."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_memory_ablations import make_model
from train_paired_memory import OUT
from audit_long_history import DEST
from train_long_history import KINDS, SEEDS


def main():
    torch.set_num_threads(2)
    configs=[json.loads((DEST/n).read_text(encoding='utf-8')) for n in ['coverage_config.json','training_config.json']]
    for cfg in configs:
        for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    mf=pd.read_csv(DEST/'query_manifest.csv');cov=pd.read_csv(DEST/'coverage.csv')
    raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'));hs=dict(np.load(DEST/'history_dataset.npz'))
    cfg=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'))
    ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    metrics=pd.read_csv(DEST/'metrics.csv');pred=pd.read_csv(DEST/'predictions.csv');runs=pd.read_csv(DEST/'runs.csv')
    assert len(runs)==15 and runs.parameters_with_gradient.eq(7145).all()
    assert np.allclose(hs['history_300'][:,-32:],raw['history'],atol=2e-6)
    eligible=cov[cov.horizon_seconds.eq(1800)].set_index('query_index')
    assert np.array_equal(mf.long_history_included,mf.probe_included & eligible.loc[mf.index,'complete'].to_numpy())
    assert pd.to_datetime(cov.latest).le(pd.to_datetime(mf.query_time.iloc[cov.query_index]).to_numpy()).all()
    sensitivity=[];gradients=[];checkpoint_rows=0
    for kind in KINDS:
        for seed in SEEDS:
            model=make_model('source_attention_matched')
            model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for split in ['validation','evaluation']:
                ix=np.flatnonzero(mf.long_history_included & mf.split.eq(split))
                history=raw['history'] if kind=='short_32' else hs['history_300' if kind=='short_128' else 'history_1800']
                b={'history':torch.tensor(history[ix],dtype=torch.float32),'source':torch.tensor(raw['source'][ix],dtype=torch.float32)}
                with torch.no_grad():z=model(b).numpy()
                decoded=np.maximum(0,np.expm1(np.clip(z*ys+ym,-20,20)))
                p=pred[pred.model.eq(kind)&pred.seed.eq(seed)&pred.split.eq(split)].set_index('query_index').loc[ix]
                assert np.allclose(decoded,p[['F_pred','T_pred']],rtol=1e-6,atol=1e-3)
                checkpoint_rows+=len(ix)
                for target in ['F','T']:
                    err=p[target+'_pred']-p[target+'_true'];r=metrics[metrics.model.eq(kind)&metrics.seed.eq(seed)&metrics.split.eq(split)&metrics.target.eq(target)].iloc[0]
                    assert np.isclose(err.abs().mean(),r.MAE) and np.isclose(np.sqrt(np.mean(err**2)),r.RMSE)
                if kind!='long_128':continue
                # Perturb values only; preserve timestamps, masks and source archive.
                for period in ['older_than_5min','last_5min']:
                    mask=b['history'][...,-1].bool() & (b['history'][...,4].lt(-1) if period=='older_than_5min' else b['history'][...,4].ge(-1))
                    changed={k:v.clone() for k,v in b.items()};changed['history'][...,:4][mask]=0
                    with torch.no_grad():other=model(changed).numpy()
                    decoded_other=np.maximum(0,np.expm1(np.clip(other*ys+ym,-20,20)))
                    sensitivity.append(dict(seed=seed,split=split,period=period,n=len(ix),points=int(mask.sum()),
                                            T_prediction_change=float(np.abs(decoded_other[:,1]-decoded[:,1]).mean()),
                                            F_prediction_change=float(np.abs(decoded_other[:,0]-decoded[:,0]).mean())))
                history=b['history'].clone().requires_grad_(True)
                response=model(dict(history=history,source=b['source']))[:,1].sum()
                gradient=torch.autograd.grad(response,history)[0][...,:4].abs().sum(-1).detach().numpy()
                valid=b['history'][...,-1].bool().numpy();older=b['history'][...,4].lt(-1).numpy() & valid
                for j,i in enumerate(ix):
                    total=gradient[j,valid[j]].sum()
                    gradients.append(dict(seed=seed,split=split,query_index=int(i),older_gradient_fraction=float(gradient[j,older[j]].sum()/max(total,1e-30))))
    pd.DataFrame(sensitivity).to_csv(DEST/'frozen_input_sensitivity.csv',index=False)
    pd.DataFrame(gradients).to_csv(DEST/'history_gradient_diagnostic.csv',index=False)
    comparisons=[]
    for split in ['validation','evaluation']:
        for target in ['F','T']:
            t=metrics[metrics.split.eq(split)&metrics.target.eq(target)].pivot(index='seed',columns='model',values='MAE')
            for name in ['short_32','short_128']:
                comparisons.append(dict(split=split,target=target,reference=name,model='long_128',
                                        improvement_percent=100*(1-t.long_128.mean()/t[name].mean()),winning_seeds=int(t.long_128.lt(t[name]).sum())))
    pd.DataFrame(comparisons).to_csv(DEST/'comparisons.csv',index=False)
    result=dict(status='passed',metrics_recomputed=len(metrics),checkpoint_predictions_recomputed=checkpoint_rows,
                original_histories_matched=156,input_hashes_unchanged=True,same_queries_all_variants=True,
                active_parameters_all_models=7145,causal_history_timestamps=True,
                sensitivity_caveat='Zero standardized values mean training mean in log space; perturbations can be out of distribution. Gradients are local sensitivity, not information utility or causal proof.')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result));print(pd.DataFrame(comparisons).to_string(index=False))
    print(pd.DataFrame(sensitivity).groupby(['split','period'])[['T_prediction_change','F_prediction_change']].mean().to_string())
    print(pd.DataFrame(gradients).groupby('split').older_gradient_fraction.agg(['mean','max']).to_string())


if __name__=='__main__':main()
