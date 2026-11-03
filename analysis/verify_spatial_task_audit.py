"""Reconcile audit exports against immutable labels and partition identities."""
import hashlib
import json
import numpy as np
import pandas as pd
from audit_spatial_task import DEST, OUT


def main():
    cfg=json.loads((DEST/'verification.json').read_text(encoding='utf-8'))
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    a=pd.read_csv(DEST/'label_audit.csv');h=pd.read_csv(DEST/'past_context_audit.csv')
    mf=pd.read_csv(OUT/'long_history_v1/query_manifest.csv',parse_dates=['query_time','label_maturity'])
    label=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'));raw=np.load(OUT/'paired_memory_v0/development_dataset.npz')
    original=np.expm1(raw['y']*label['label_log_std']+label['label_log_mean'])
    assert len(a)==len(h)==len(mf)==156 and np.array_equal(a.query_index,np.arange(156))
    assert np.allclose(a[['F_reconstructed','T_reconstructed']],original,rtol=2e-5,atol=.02)
    assert np.allclose(a.duration_hours,(mf.label_maturity-mf.query_time).dt.total_seconds()/3600)
    parts=['observed_running_hours','observed_nonrunning_hours','transition_unknown_hours','invalid_endpoint_hours','file_boundary_hours','logging_gap_hours','nonincreasing_hours']
    assert a[parts].ge(0).all().all() and np.allclose(a[parts].sum(axis=1),a.duration_hours)
    assert a.label_positions.between(4,5).all() and h.safe_fraction.between(0,1).all()
    assert np.array_equal(a.included,mf.probe_included) and np.array_equal(h.strict_continuous_30min,mf.long_history_included)
    assert a[a.included].groupby('split').size().to_dict()==dict(train=91,validation=30,evaluation=32)
    assert np.allclose(h.safe_fraction*1800,h.observed_safe_seconds)
    expected=a[a.included].groupby('split')[['duration_hours']+parts].sum()
    saved=pd.read_csv(DEST/'duration_partition_summary.csv',index_col='split').loc[expected.index,expected.columns]
    assert np.allclose(saved,expected)
    result=dict(status='passed',immutable_labels_reconciled=156,duration_partitions_reconciled=156,
                past_coverage_rows_checked=156,input_hashes_unchanged=True,trained_models=0,
                caveat='Endpoint-defined interval proxies do not reconstruct exact operational duration or causal geology')
    (DEST/'independent_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
