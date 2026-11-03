"""Check ablation artifacts and inspect learned memory retrieval concentration."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_memory_ablations import SOURCE, DEST, KINDS, SEEDS, DIM, make_model, transformed, take


def main():
    torch.set_num_threads(2)
    config=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for name,digest in config['source_hashes'].items():
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==digest
    pred=pd.read_csv(DEST/'predictions.csv');metrics=pd.read_csv(DEST/'metrics.csv')
    old=pd.read_csv(SOURCE/'predictions.csv')
    for r in metrics.itertuples():
        p=pred[pred.model.eq(r.model)&pred.seed.eq(r.seed)&pred.split.eq(r.split)]
        e=p[f'{r.target}_pred']-p[f'{r.target}_true']
        assert len(p)==r.n
        assert np.isclose(e.abs().mean(),r.MAE,rtol=1e-6)
        assert np.isclose(np.sqrt(np.mean(e**2)),r.RMSE,rtol=1e-6)
        base=old[old.model.eq('persistence')&old.split.eq(r.split)]
        b=(base[f'{r.target}_pred']-base[f'{r.target}_true']).abs().mean()
        assert np.isclose(100*(1-e.abs().mean()/b),r.skill_percent,atol=1e-5)
    counts=pd.read_csv(DEST/'parameter_counts.csv')
    assert counts.parameters_with_gradient.sub(7138).abs().le(10).all()
    raw=dict(np.load(SOURCE/'development_dataset.npz'))
    manifest=pd.read_csv(SOURCE/'query_manifest.csv')
    a=transformed(raw,'paired_memory');shuffled=transformed(raw,'paired_shuffled_source')
    assert torch.equal(a['history'],shuffled['history']) and torch.equal(a['memory_y'],shuffled['memory_y'])
    for i in range(len(manifest)):
        valid=raw['memory_mask'][i]
        x=a['memory_source'][i,valid].numpy().reshape(valid.sum(),-1)
        y=shuffled['memory_source'][i,valid].numpy().reshape(valid.sum(),-1)
        assert sorted(map(tuple,x))==sorted(map(tuple,y))
    diagnostic=[]
    for seed in SEEDS:
        m=make_model('paired_memory')
        m.load_state_dict(torch.load(DEST/'models'/f'paired_memory_{seed}.pt',weights_only=True)['state_dict'])
        m.eval()
        for split in ['validation','evaluation']:
            ix=np.flatnonzero(manifest.split.eq(split));b=take(a,ix)
            with torch.no_grad():
                h=m.hist(b['history']);u=m.src(b['source'])
                bs,ms,steps,feat=b['memory_history'].shape
                mh=m.hist(b['memory_history'].reshape(bs*ms,steps,feat)).reshape(bs,ms,DIM)
                mu=m.src(b['memory_source'].reshape(bs*ms,5,6)).reshape(bs,ms,DIM)
                q=m.query(torch.cat([h,u],-1));k=m.key(torch.cat([mh,mu],-1))
                score=(q[:,None,:]*k).sum(-1)/(DIM**.5)
                w=score.masked_fill(~b['memory_mask'],-1e4).softmax(-1)
                entropy=-(w*torch.log(w.clamp_min(1e-12))).sum(-1)/torch.log(b['memory_mask'].sum(-1).float())
                base=m(b)
                changed=take(shuffled,ix)
                perm=m(changed)
                diagnostic.append(dict(seed=seed,split=split,normalized_attention_entropy_mean=float(entropy.mean()),
                                       max_attention_weight_mean=float(w.max(-1).values.mean()),
                                       uniform_weight_mean=float((1/b['memory_mask'].sum(-1).float()).mean()),
                                       support_shuffle_standardized_prediction_abs_change=float((base-perm).abs().mean())))
    pd.DataFrame(diagnostic).to_csv(DEST/'retrieval_diagnostics.csv',index=False)
    result=dict(status='passed',metric_rows_recomputed=len(metrics),source_artifact_hashes_unchanged=True,
                gradient_parameter_difference_at_most=10,
                checks=['MAE RMSE skill recomputation','capacity counts','support-only permutation preserves available data',
                        'reference prediction reproduction in training script'],
                note='Diagnostics describe this fit; neither high entropy nor a single shuffle establishes universal mechanism failure')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    print(pd.DataFrame(diagnostic).to_string(index=False),flush=True)


if __name__=='__main__':main()
