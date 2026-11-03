"""Audit causal continuous target histories before choosing any score-based action."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train_paired_memory import OUT

DEST=OUT/'long_history_v1'
HORIZONS=[300,900,1800,3600,7200]
PRIMARY=1800
POINTS=128


def main():
    DEST.mkdir(exist_ok=True)
    paths=[OUT/'g0_layout_probe/TBM9_position_candidates.parquet']+sorted((OUT/'canonical').glob('TBM9-*.parquet'))
    paths += [OUT/'paired_memory_v0/config.json',OUT/'paired_memory_v0/development_dataset.npz',OUT/'mechanism_probes_v1/query_manifest.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    d=pd.read_parquet(paths[0]);parts=[]
    for p in sorted((OUT/'canonical').glob('TBM9-*.parquet')):
        g=pd.read_parquet(p,columns=['time','source_id','n','p']);g['row']=g.groupby('source_id',sort=False).cumcount();parts.append(g)
    c=pd.concat(parts,ignore_index=True)
    d=d.merge(c,on=['source_id','row'],suffixes=('','_core'),validate='one_to_one')
    assert d.time.eq(d.time_core).all()
    vp=d.v/d.p.where(d.p>0)
    repair=(~np.isfinite(d.n))|(d.n>12)|(d.n<0)
    d['n']=d.n.where(~repair,vp.where(vp.between(0,12)))
    d=d.sort_values(['time','source_id','row'],kind='stable').reset_index(drop=True)
    valid=np.isfinite(d[['F','T','n','v']]).all(axis=1)&d[['F','T','n','v']].ge(0).all(axis=1)&~d.time_conflict
    times=d.time.to_numpy(dtype='datetime64[ns]');values=d[['F','T','n','v']].to_numpy(float);sids=d.source_id.to_numpy()
    good=valid.to_numpy();delta=np.diff(times)/np.timedelta64(1,'s')
    breaks=np.r_[True,(delta<=0)|(delta>60)|(sids[1:]!=sids[:-1])|~good[1:]|~good[:-1]]
    starts=np.maximum.accumulate(np.where(breaks,np.arange(len(d)),0))
    mf=pd.read_csv(OUT/'mechanism_probes_v1/query_manifest.csv',parse_dates=['query_time'])
    cfg=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'))
    raw=dict(np.load(OUT/'paired_memory_v0/development_dataset.npz'))
    mean=np.array(cfg['input_mean']);std=np.array(cfg['input_std'])
    arrays={f'history_{h}':np.zeros((len(mf),POINTS,6),dtype=np.float32) for h in HORIZONS}
    rows=[];original_checks=0
    for i,r in mf.iterrows():
        q=np.datetime64(r.query_time);end=int(np.searchsorted(times,q,side='right'))
        assert end and times[end-1]==q and good[end-1]
        tail=int(starts[end-1])
        for h in HORIZONS:
            lo=int(np.searchsorted(times,q-np.timedelta64(h,'s'),side='left'))
            ix=np.arange(max(lo,tail),end)
            span=float((times[ix[-1]]-times[ix[0]])/np.timedelta64(1,'s'))
            complete=span>=h-60 and len(ix)>=4
            chosen=ix[np.unique(np.linspace(0,len(ix)-1,min(POINTS,len(ix))).round().astype(int))]
            x=arrays[f'history_{h}'][i]
            x[-len(chosen):,:4]=(np.log1p(values[chosen])-mean)/std
            # Common physical-time units for all lengths, with no interpolation.
            x[-len(chosen):,4]=(times[chosen]-q)/np.timedelta64(1,'s')/300
            x[-len(chosen):,5]=1
            assert (times[chosen]<=q).all() and np.all(good[chosen])
            rows.append(dict(query_index=i,bin_id=r.bin_id,split=r.split,included=bool(r.probe_included),horizon_seconds=h,
                             available_points=len(ix),retained_points=len(chosen),span_seconds=span,complete=complete,
                             earliest=str(times[ix[0]]),latest=str(times[ix[-1]]),source_id=int(sids[end-1])))
            if h==300:
                # Reconstruct the original last-32 input exactly as a lineage check.
                old=np.zeros((32,6),dtype=np.float32);pick=ix[-32:]
                old[-len(pick):,:4]=(np.log1p(values[pick])-mean)/std
                old[-len(pick):,4]=(times[pick]-q)/np.timedelta64(1,'s')/300;old[-len(pick):,5]=1
                assert np.allclose(old,raw['history'][i],atol=2e-6),f'Original history mismatch {i}'
                original_checks+=1
    detail=pd.DataFrame(rows)
    # Primary horizon fixed before any long-history training or metric viewing.
    primary=detail[detail.horizon_seconds.eq(PRIMARY)].set_index('query_index')
    common=mf.probe_included.to_numpy() & primary.loc[np.arange(len(mf)),'complete'].to_numpy()
    mf['long_history_included']=common;mf.to_csv(DEST/'query_manifest.csv',index=False)
    detail.to_csv(DEST/'coverage.csv',index=False)
    summary=detail[detail.included].groupby(['split','horizon_seconds']).agg(queries=('query_index','size'),complete_queries=('complete','sum'),median_span_seconds=('span_seconds','median')).reset_index()
    summary.to_csv(DEST/'coverage_summary.csv',index=False)
    np.savez_compressed(DEST/'history_dataset.npz',**arrays)
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    config=dict(primary_horizon_seconds=PRIMARY,retained_points=POINTS,horizons_seconds=HORIZONS,
                continuity='Same source file, finite nonnegative four signals, no conflict, consecutive gaps 0<dt<=60 s',
                full_coverage='Earliest point within60 s of requested start and at least4 points',
                sampling='At most128 uniformly selected real observations; no interpolation; relative time divided by300 for all lengths',
                input_hashes=hashes,original_300s_histories_matched=original_checks,
                primary_split_counts=mf[mf.long_history_included].split.value_counts().to_dict(),
                policy='Only audit coverage before training; do not pick length by developmental evaluation scores',
                caveat='Strict continuity can select for uninterrupted logging; common-subset results have narrower scope')
    (DEST/'coverage_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print('PRIMARY',config['primary_split_counts'],flush=True)


if __name__=='__main__':main()
