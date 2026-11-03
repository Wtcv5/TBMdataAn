"""Independent artifact checks for the developmental paired-memory run."""
import json
import numpy as np
import pandas as pd
import torch
from train_paired_memory import DEST, OUT, Model, VARIANTS


def main():
    torch.set_num_threads(2)
    config=json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    mf=pd.read_csv(DEST/'query_manifest.csv',parse_dates=['query_time','label_maturity','source_maturity'])
    assert mf.query_time.is_monotonic_increasing
    assert mf.source_maturity.le(mf.query_time).all()
    assert mf.loc[mf.split.eq('train'),'label_maturity'].lt(pd.Timestamp(config['validation_start'])).all()
    assert mf.loc[mf.split.eq('validation'),'label_maturity'].lt(pd.Timestamp(config['evaluation_start'])).all()
    ep={m:pd.read_csv(OUT/'g0_geometry_availability'/f'{m}_cell_episodes_5m.csv',index_col='bin_id',parse_dates=['completion_time']) for m in ['TBM9','TBM10']}
    references=0
    for r in mf.itertuples():
        for k in str(r.support_bins).split(';'):
            assert all(ep[m].loc[int(k),'completion_time']<=r.query_time for m in ep)
            references+=1
    pred=pd.read_csv(DEST/'predictions.csv')
    metrics=pd.read_csv(DEST/'metrics.csv')
    for r in metrics.itertuples():
        p=pred[pred.model.eq(r.model)&pred.seed.eq(r.seed)&pred.split.eq(r.split)]
        error=p[f'{r.target}_pred']-p[f'{r.target}_true']
        assert len(p)==r.n
        assert np.isclose(error.abs().mean(),r.MAE,rtol=1e-6)
        assert np.isclose(np.sqrt(np.mean(error**2)),r.RMSE,rtol=1e-6)
        base=pred[pred.model.eq('persistence')&pred.split.eq(r.split)]
        baseline=(base[f'{r.target}_pred']-base[f'{r.target}_true']).abs().mean()
        assert np.isclose(100*(1-error.abs().mean()/baseline),r.skill_percent,atol=1e-5)
    raw=dict(np.load(DEST/'development_dataset.npz'))
    ix=np.flatnonzero(raw['memory_mask'].sum(1)<raw['memory_mask'].shape[1])[:2]
    b={k:torch.tensor(v[ix],dtype=torch.bool if k=='memory_mask' else torch.float32) for k,v in raw.items() if k!='persistence'}
    counts=[]
    for kind in VARIANTS:
        model=Model(kind)
        model.load_state_dict(torch.load(DEST/'models'/f'{kind}_42.pt',weights_only=True)['state_dict'])
        model.eval()
        with torch.no_grad():
            expected=model(b)
            changed={k:v.clone() for k,v in b.items()}
            mask=~b['memory_mask']
            for k in ['memory_history','memory_source','memory_y']:
                changed[k][mask]=10
            actual=model(changed)
            assert torch.allclose(expected,actual,atol=1e-6), 'padded support changed prediction'
        model.zero_grad();model(b).sum().backward()
        counts.append(dict(model=kind,registered_parameters=sum(p.numel() for p in model.parameters()),
                           parameters_with_gradient=sum(p.numel() for p in model.parameters() if p.grad is not None)))
    pd.DataFrame(counts).to_csv(DEST/'parameter_counts.csv',index=False)
    result=dict(status='passed',metric_rows_recomputed=len(metrics),support_maturity_references_checked=references,
                split_counts=mf.split.value_counts().to_dict(),checks=['time split and label purge','source maturity',
                'support maturity','MAE RMSE skill recomputation','padded memory invariance'],
                limitations='Artifact checks do not certify geography, statistical independence, or novel method effectiveness')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
