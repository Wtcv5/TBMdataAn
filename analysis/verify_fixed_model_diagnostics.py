"""Reconcile diagnostics with original metrics and independently recompute groups."""
import hashlib
import json
import numpy as np
import pandas as pd
from diagnose_fixed_models import DEST, OUT


def main():
    cfg = json.loads((DEST/'config.json').read_text(encoding='utf-8'))
    for path, digest in cfg['input_hashes'].items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == digest
    f = pd.read_csv(DEST/'query_conditions.csv').set_index('query_index')
    e = pd.read_csv(DEST/'query_errors.csv')
    m = pd.read_csv(DEST/'condition_metrics.csv')
    assert f[f.included].groupby('split').size().to_dict() == dict(train=91,validation=30,evaluation=32)
    original = pd.read_csv(OUT/'attention_modulation_v1/metrics.csv')
    checked = 0
    for r in m.itertuples():
        d = pd.read_csv(DEST/'paired_query_errors.csv')
        d = d[d.comparison.eq(r.comparison) & d.target.eq(r.target) & d.split.eq(r.split)]
        if r.condition != 'all':
            expected = f.loc[d.query_index,r.condition].astype(str).to_numpy()
            d = d[expected == str(r.group)]
        assert len(d) == r.n
        assert np.isclose(d.candidate_error.mean(),r.candidate_MAE)
        assert np.isclose(d.reference_error.mean(),r.reference_MAE)
        assert np.isclose(100*(1-d.candidate_error.mean()/d.reference_error.mean()),r.improvement_percent)
        checked += 1
    for model in ['attention_baseline','attention_state_film','attention_state_product']:
        for split in ['validation','evaluation']:
            for target in ['F','T']:
                old = original[original.model.eq(model)&original.split.eq(split)&original.target.eq(target)]
                new = e[e.model.eq(model)&e.split.eq(split)&e.target.eq(target)]
                assert np.isclose(old.MAE.mean(),new.abs_error.mean())
    for feature, thresholds in cfg['thresholds_from_91_training_queries'].items():
        train = f[f.included & f.split.eq('train')][feature]
        assert np.allclose(np.quantile(train,[.25,.5,.75]),thresholds)
    assert 'target_duration_hours' in cfg['outcome_only_fields']
    assert 'target_duration_hours' not in cfg['thresholds_from_91_training_queries']
    result = dict(status='passed',group_metrics_recomputed=checked,
                  original_metrics_reconciled=12,input_hashes_unchanged=True,
                  split_counts=dict(train=91,validation=30,evaluation=32),
                  grouping_thresholds_training_only=True,trained_models=0)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
