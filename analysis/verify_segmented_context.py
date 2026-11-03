"""Check every causal observation against the repaired source cache."""
import hashlib
import json
import numpy as np
import pandas as pd
from prepare_segmented_context import DEST, OUT
from audit_spatial_task import load_target


def main():
    cfg=json.loads((DEST/'data_config.json').read_text(encoding='utf-8'))
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    d,_=load_target();lookup=d.set_index(['source_id','row']);times=d.time.to_numpy(dtype='datetime64[ns]')
    a=np.load(DEST/'context_dataset.npz');x=a['segments'];lengths=a['lengths']
    mf=pd.read_csv(DEST/'query_manifest.csv',parse_dates=['query_time']);lineage=pd.read_csv(DEST/'observation_lineage.csv',parse_dates=['time']);segments=pd.read_csv(DEST/'segments.csv')
    old=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'));mean=np.array(old['input_mean']);std=np.array(old['input_std'])
    assert np.array_equal((x[...,-1]>0).sum(-1),lengths)
    assert np.array_equal(lengths.sum(-1),mf.context_points)
    assert lineage.groupby(['query_index','source_id','source_row']).size().eq(1).all()
    points=0
    for i,r in mf.iterrows():
        g=lineage[lineage.query_index.eq(i)];q=np.datetime64(r.query_time)
        ix=np.arange(np.searchsorted(times,q-np.timedelta64(1800,'s'),'left'),np.searchsorted(times,q,'right'))
        expected=d.iloc[ix];expected=expected[expected.valid]
        assert set(zip(g.source_id,g.source_row))==set(zip(expected.source_id,expected.row))
        assert g.time.le(r.query_time).all() and g.time.ge(r.query_time-pd.Timedelta(minutes=30)).all()
        for j,z in g.groupby('segment'):
            src=lookup.loc[list(zip(z.source_id,z.source_row))]
            assert src.valid.all()
            assert z.source_id.nunique()==1
            dt=z.time.diff().dt.total_seconds().dropna();assert dt.gt(0).all() and dt.le(60).all()
            indices=d.index[d.source_id.eq(z.source_id.iloc[0])&d.row.isin(z.source_row)].to_numpy()
            assert np.all(np.diff(indices)==1)
            encoded=x[i,int(j),:len(z)]
            assert np.allclose(encoded[:,:4],(np.log1p(src[['F','T','n','v']].to_numpy())-mean)/std,atol=2e-6)
            assert np.allclose(encoded[:,4],(z.time-r.query_time).dt.total_seconds()/300,atol=1e-6)
            points+=len(z)
    result=dict(status='passed',queries_checked=len(mf),source_observations_reconciled=points,segments_checked=len(segments),
                all_valid_observations_preserved=True,causal_timestamps=True,no_within_segment_gap_bridging=True,input_hashes_unchanged=True)
    (DEST/'data_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
