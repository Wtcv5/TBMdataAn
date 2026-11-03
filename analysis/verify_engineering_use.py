"""Recompute frozen diagnostic counts and preserve undefined recalls."""
import hashlib
import json
import numpy as np
import pandas as pd
from evaluate_engineering_use import DEST, SOURCE


def main():
    cfg=json.loads((DEST/'protocol.json').read_text())
    for name,digest in cfg['input_hashes'].items():assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==digest
    raw=np.load(SOURCE/'dataset.npz');lc=json.loads((SOURCE/'data_config.json').read_text());mf=pd.read_csv(SOURCE/'query_manifest.csv')
    labels=np.expm1(raw['y']*np.array(lc['label_log_std'])+lc['label_log_mean']);p=pd.read_csv(SOURCE/'predictions.csv');metrics=pd.read_csv(SOURCE/'metrics.csv');kpi=pd.read_csv(DEST/'all_seed_kpis.csv')
    for j,target in enumerate(['F','T']):
        for q in [.75,.9]:assert np.isclose(np.quantile(labels[mf.split.eq('train'),j],q),cfg['thresholds'][target][str(q)])
    for selected in cfg['selection']:
        g=metrics[metrics.model.eq(selected['model'])&metrics.split.eq('validation')&metrics.target.eq('T')].sort_values(['MAE','seed'])
        assert int(g.iloc[0].seed)==selected['seed']
    checked=0
    for r in kpi.itertuples():
        ix=np.flatnonzero(mf.split.eq(r.split));j=['F','T'].index(r.target);y=labels[ix,j]
        if r.model=='persistence':prediction=raw['persistence'][ix,j]
        else:
            g=p[p.model.eq(r.model)&p.seed.eq(r.seed)&p.split.eq(r.split)].set_index('query_index').loc[ix]
            prediction=g[r.target+'_pred'].to_numpy();assert np.allclose(y,g[r.target+'_true'])
        high=y>=r.threshold;flag=prediction>=r.threshold
        expected=[int((high&flag).sum()),int((~high&flag).sum()),int((high&~flag).sum()),int((~high&~flag).sum())]
        assert expected==[r.TP,r.FP,r.FN,r.TN] and sum(expected)==r.n and len(y)==r.n
        assert high.sum()==r.actual_high and flag.sum()==r.predicted_high
        if not high.any():assert pd.isna(r.recall) and pd.isna(r.high_MAE)
        else:assert np.isclose(r.recall,r.TP/r.actual_high)
        if not flag.any():assert pd.isna(r.precision)
        else:assert np.isclose(r.precision,r.TP/r.predicted_high)
        assert np.isclose(np.abs(prediction-y).mean(),r.MAE) and np.isclose((prediction-y).mean(),r.signed_bias)
        top=int(np.ceil(len(y)/4));a=set(np.argsort(-y,kind='stable')[:top]);b=set(np.argsort(-prediction,kind='stable')[:top])
        assert r.top_quarter_k==top and r.top_quarter_overlap==len(a&b) and np.isclose(r.top_quarter_recall,len(a&b)/top);checked+=1
    cov=pd.read_csv(DEST/'load_range_coverage.csv')
    for r in cov.itertuples():
        y=labels[mf.split.eq(r.split),['F','T'].index(r.target)]
        assert len(y)==r.n and np.isclose(y.min(),r.minimum) and np.isclose(y.max(),r.maximum)
        assert int((y>=r.training_q75).sum())==r.above_training_q75
    result=dict(status='passed',diagnostic_rows_recomputed=checked,thresholds_training_only=True,
                seed_selection_validation_only=True,undefined_recall_preserved=True,no_refit_or_threshold_tuning=True,input_hashes_unchanged=True)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
