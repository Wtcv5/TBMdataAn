"""Reconstruct spatial labels and partition their observed calendar duration."""
import hashlib
import json
import numpy as np
import pandas as pd
from train_paired_memory import OUT

DEST=OUT/'spatial_task_audit_v1'


def load_target():
    paths=[OUT/'g0_layout_probe/TBM9_position_candidates.parquet']+sorted((OUT/'canonical').glob('TBM9-*.parquet'))
    d=pd.read_parquet(paths[0]);parts=[]
    for path in paths[1:]:
        g=pd.read_parquet(path,columns=['source_id','time','n','p']);g['row']=g.groupby('source_id',sort=False).cumcount();parts.append(g)
    d=d.merge(pd.concat(parts,ignore_index=True),on=['source_id','row'],suffixes=('','_core'),validate='one_to_one')
    assert d.time.eq(d.time_core).all()
    vp=d.v/d.p.where(d.p>0);repair=(~np.isfinite(d.n))|d.n.gt(12)|d.n.lt(0)
    d['n']=d.n.where(~repair,vp.where(vp.between(0,12)))
    d['valid']=np.isfinite(d[['F','T','n','v']]).all(axis=1)&d[['F','T','n','v']].ge(0).all(axis=1)&~d.time_conflict
    d['running']=d.valid&d[['F','T','n','v']].gt(0).all(axis=1)
    return d.sort_values(['time','source_id','row'],kind='stable').reset_index(drop=True),paths


def main():
    DEST.mkdir(exist_ok=True);d,paths=load_target()
    paths += [OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/config.json',
              OUT/'long_history_v1/query_manifest.csv',OUT/'g0_geometry_availability/TBM9_cell_episodes_5m.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    mf=pd.read_csv(OUT/'long_history_v1/query_manifest.csv',parse_dates=['query_time','label_maturity'])
    ep=pd.read_csv(paths[-1],index_col='bin_id',parse_dates=['entry_time','completion_time'])
    raw=np.load(OUT/'paired_memory_v0/development_dataset.npz');cfg=json.loads((OUT/'paired_memory_v0/config.json').read_text(encoding='utf-8'))
    truth=np.expm1(raw['y']*cfg['label_log_std']+cfg['label_log_mean'])
    times=d.time.to_numpy(dtype='datetime64[ns]');rows=[];histories=[]
    for i,r in mf.iterrows():
        lo=int(np.searchsorted(times,np.datetime64(r.query_time),'left'));hi=int(np.searchsorted(times,np.datetime64(r.label_maturity),'right'))
        g=d.iloc[lo:hi].copy();dt=g.time.diff().dt.total_seconds().to_numpy()[1:]
        assert g.time.iloc[0]==r.query_time and g.time.iloc[-1]==r.label_maturity and (dt>=0).all()
        valid=g.valid.to_numpy();run=g.running.to_numpy();sid=g.source_id.to_numpy()
        tags=np.full(len(dt),'transition_unknown',dtype=object)
        tags[valid[:-1]&valid[1:]&~run[:-1]&~run[1:]]='observed_nonrunning'
        tags[run[:-1]&run[1:]]='observed_running'
        tags[~valid[:-1]|~valid[1:]]='invalid_endpoint'
        tags[sid[:-1]!=sid[1:]]='file_boundary'
        tags[dt>60]='logging_gap'
        tags[dt<=0]='nonincreasing'
        duration=(r.label_maturity-r.query_time).total_seconds()
        partition={k+'_hours':float(dt[tags==k].sum()/3600) for k in ['observed_running','observed_nonrunning','transition_unknown','invalid_endpoint','file_boundary','logging_gap','nonincreasing']}
        assert np.isclose(sum(partition.values())*3600,duration)
        selected=g[(g.time<r.label_maturity)&g.running&g.position_candidate.ge(r.bin_id*5)&g.position_candidate.lt((r.bin_id+1)*5)]
        assert selected.time.iloc[0]==r.query_time
        ag=selected.groupby('position_candidate')[['F','T']].mean();label=ag.mean().to_numpy()
        assert len(ag)>=4 and np.allclose(label,truth[i],rtol=2e-5,atol=.02)
        # Count separate running fragments inside the candidate cell; breaks
        # include missing logging, invalid/nonrunning rows and source changes.
        belongs=g.position_candidate.ge(r.bin_id*5)&g.position_candidate.lt((r.bin_id+1)*5)&g.time.lt(r.label_maturity)
        active=(g.running&belongs).to_numpy()
        breaks=np.r_[True,(dt<=0)|(dt>60)|(sid[1:]!=sid[:-1])|~active[:-1]]
        fragments=int((active&breaks).sum())
        rows.append(dict(query_index=i,bin_id=r.bin_id,split=r.split,included=bool(r.probe_included),
                         long_history_included=bool(r.long_history_included),duration_hours=duration/3600,
                         records=len(g),running_label_rows=len(selected),label_positions=len(ag),
                         running_fragments=fragments,label_source_files=selected.source_id.nunique(),
                         logging_gaps=int((dt>60).sum()),max_gap_hours=float(dt.max()/3600),
                         F_reconstructed=label[0],T_reconstructed=label[1],F_original=truth[i,0],T_original=truth[i,1],
                         **partition))
        # Audit observation coverage before query without filling a gap or
        # fitting a model. This is not a new qualified model input.
        start=r.query_time-pd.Timedelta(minutes=30)
        h=d.iloc[np.searchsorted(times,np.datetime64(start),'left'):lo+1]
        delta=h.time.diff().dt.total_seconds().to_numpy()[1:];v=h.valid.to_numpy();s=h.source_id.to_numpy()
        safe=(delta>0)&(delta<=60)&v[:-1]&v[1:]&(s[:-1]==s[1:])
        histories.append(dict(query_index=i,split=r.split,included=bool(r.probe_included),
                              strict_continuous_30min=bool(r.long_history_included),
                              observed_safe_seconds=float(delta[safe].sum()),safe_fraction=float(delta[safe].sum()/1800),
                              valid_records=int(h.valid.sum()),invalid_records=int((~h.valid).sum()),
                              logging_gaps=int((delta>60).sum()),file_boundaries=int((s[1:]!=s[:-1]).sum()),
                              available_span_seconds=float((h.time.iloc[-1]-h.time.iloc[0]).total_seconds())))
    a=pd.DataFrame(rows);h=pd.DataFrame(histories)
    a.to_csv(DEST/'label_audit.csv',index=False);h.to_csv(DEST/'past_context_audit.csv',index=False)
    cols=[c for c in a if c.endswith('_hours') and c!='max_gap_hours']
    summary=a[a.included].groupby('split')[cols].sum();summary.to_csv(DEST/'duration_partition_summary.csv')
    descriptions=a[a.included].groupby('split').agg(queries=('query_index','size'),median_duration_hours=('duration_hours','median'),median_running_fragments=('running_fragments','median'),multi_fragment_queries=('running_fragments',lambda x:int(x.gt(1).sum())),multi_file_labels=('label_source_files',lambda x:int(x.gt(1).sum())),median_gap_hours=('logging_gap_hours','median'))
    descriptions.to_csv(DEST/'label_summary.csv')
    hs=h[h.included].groupby('split').agg(queries=('query_index','size'),strict_30min_queries=('strict_continuous_30min','sum'),safe_fraction_median=('safe_fraction','median'),safe_fraction_min=('safe_fraction','min'),invalid_query_count=('invalid_records',lambda x:int(x.gt(0).sum())),gap_query_count=('logging_gaps',lambda x:int(x.gt(0).sum())),boundary_query_count=('file_boundaries',lambda x:int(x.gt(0).sum())))
    hs.to_csv(DEST/'context_summary.csv')
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    result=dict(status='passed',label_reconstructions=len(a),duration_partitions_checked=len(a),input_hashes=hashes,
                observation_policy='Intervals <=60s classified by both endpoint states. These are observed-state proxies, not exact active/stop durations. Gaps>60s unknown; file boundaries separate.',
                limitations='Post-query label audit is for task diagnosis only; no future coverage or duration feature is admitted to a model; past coverage audit does not authorize bridging gaps.')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(descriptions.to_string());print(summary.to_string());print(hs.to_string())


if __name__=='__main__':main()
