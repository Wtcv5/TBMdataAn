"""Independently check rebuilt capacity caches and every indexed window."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/outputs';DEST=OUT/'data_capacity_v1'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    inventory=json.loads((DEST/'inventory_verification.json').read_text(encoding='utf-8'))
    assert inventory['status']=='passed' and inventory['sha_mismatches']==0
    stats=pd.read_csv(DEST/'machine_capacity.csv');coverage=pd.read_csv(DEST/'window_capacity.csv')
    original_flags=pd.read_csv(OUT/'standard_v1/flag_summary.csv')
    total=0;cohorts=0;rows=[]
    for machine in stats.machine:
        d=pd.read_parquet(DEST/f'{machine}_capacity.parquet')
        times=d.time.to_numpy(dtype='datetime64[ns]');source=d.source_id.to_numpy();count=len(d)
        assert count==int(stats[stats.machine.eq(machine)].iloc[0].rows)
        for stream,g in d.groupby('stream',observed=True):
            old=original_flags[original_flags.stream.eq(stream)].iloc[0]
            assert len(g)==old.rows and int(g.active.sum())==old.active and int(g.valid_core.sum())==old.valid_core
        numeric=np.isfinite(d.n_set)&np.isfinite(d.v_set)&d.n_set.between(0,12)&d.v_set.ge(0)
        assert np.array_equal(d.command_candidate.to_numpy(),(numeric&d.valid_core&d.p0_n_ok).to_numpy())
        for mode in ['core4','commands6','torque_only']:
            if mode=='torque_only':
                valid=np.isfinite(d['T'])&d['T'].between(0,12000)&~d.q_time_conflict
                active=np.asarray(valid&d['T'].gt(0));hist_valid=np.asarray(valid);label_valid=np.asarray(valid)
            else:
                label_valid=d.valid_core.to_numpy();active=label_valid&d.active.to_numpy()
                hist_valid=label_valid if mode=='core4' else label_valid&d.command_candidate.to_numpy()
            invalid_prefix=np.r_[0,np.cumsum(~label_valid)]
            for horizon in [20,30]:
                f=DEST/f'{machine}_{mode}_{horizon}s_windows.csv'
                w=pd.read_csv(f,parse_dates=['history_start','query_time','label_time'])
                expected=coverage[coverage.machine.eq(machine)&coverage['mode'].eq(mode)&coverage.horizon_seconds.eq(horizon)].iloc[0]
                assert len(w)==expected.nonoverlapping_windows and w.day.nunique()==expected.days
                q=w.query_row.to_numpy(int);lab=w.label_row.to_numpy(int)
                assert (q>=3).all() and (q<count).all() and (lab<count).all()
                hist=q[:,None]+np.arange(-3,1)[None,:]
                assert hist_valid[hist].all() and active[q].all() and label_valid[lab].all()
                assert np.array_equal(np.searchsorted(times,times[q]+np.timedelta64(horizon,'s')),lab)
                assert np.array_equal(w.history_start.to_numpy(),times[q-3])
                assert np.array_equal(w.query_time.to_numpy(),times[q])
                assert np.array_equal(w.label_time.to_numpy(),times[lab])
                assert (times[q[1:]-3]>times[lab[:-1]]).all()
                assert (source[hist]==source[q,None]).all() and (source[q]==source[lab]).all()
                gaps=np.diff(times[hist],axis=1)/np.timedelta64(1,'s')
                assert ((gaps>0)&(gaps<=60)).all()
                assert (invalid_prefix[lab+1]-invalid_prefix[q]==0).all()
                lag=(times[lab]-times[q])/np.timedelta64(1,'s')
                assert ((lag>=horizon)&(lag<=horizon+5)).all()
                assert int(d['T'].iloc[lab].eq(0).sum())==expected.zero_future_labels
                # Check maximality of greedy non-overlap selection: every qualified
                # anchor reported by the independent vector rule is accounted for.
                dt=np.diff(times)/np.timedelta64(1,'s')
                link=(dt>0)&(dt<=60)&(source[1:]==source[:-1])
                bad_history=np.r_[True,~link|~hist_valid[1:]|~hist_valid[:-1]]
                ix=np.arange(count);start=np.maximum.accumulate(np.where(bad_history,ix,0))
                future=np.searchsorted(times,times+np.timedelta64(horizon,'s'));safe=np.minimum(future,count-1)
                seg=np.cumsum(np.r_[True,~link|~label_valid[1:]|~label_valid[:-1]])
                full_lag=(times[safe]-times)/np.timedelta64(1,'s')
                allowed=(ix-start>=3)&hist_valid&active&(future<count)&(full_lag>=horizon)&(full_lag<=horizon+5)&label_valid[safe]&(seg==seg[safe])
                anchors=np.flatnonzero(allowed);assert len(anchors)==expected.overlapping_candidates
                selected=[];last=-1
                for anchor in anchors:
                    if last<0 or times[anchor-3]>times[last]:
                        selected.append(anchor);last=int(safe[anchor])
                assert np.array_equal(q,np.asarray(selected,dtype=int))
                total+=len(w);cohorts+=1
        rows.append(dict(machine=machine,rows=count,source_lineage_and_P1_counts=True,all6cohorts_verified=True))
        print('VERIFIED',machine,count,flush=True)
    pairs=pd.read_csv(DEST/'pair_feasibility.csv');cold=pd.read_csv(DEST/'coldstart_feasibility.csv')
    for r in pairs.itertuples():
        s=pd.read_csv(DEST/f'{r.source}_{r.mode}_{r.horizon_seconds}s_windows.csv',parse_dates=['history_start','label_time'])
        prior=s[s.label_time.lt(pd.Timestamp(r.validation_start))]
        assert len(prior)==r.source_train+r.source_validation
    for r in cold.itertuples():
        s=pd.read_csv(DEST/f'{r.source}_{r.mode}_{r.horizon_seconds}s_windows.csv',parse_dates=['label_time'])
        assert int(s.label_time.lt(pd.Timestamp(r.target_first_history)).sum())==r.source_windows_mature_before_target_start
    pd.DataFrame(rows).to_csv(DEST/'independent_window_checks.csv',index=False)
    result=dict(status='passed',raw_csv_files=inventory['csv_files'],raw_sha256_matches=inventory['csv_files'],
        rebuilt_rows=int(stats.rows.sum()),valid_active_rows=int(stats.valid_active_rows.sum()),
        major5_valid_active_rows=int(stats[stats.machine.isin(['TBM5','TBM6','TBM8','TBM9','TBM10'])].valid_active_rows.sum()),
        machines=len(stats),cohorts=cohorts,indexed_windows_checked=total,
        note='Summed windows overlap across alternative tasks/horizons;not a count of independent samples.',
        coldstart_source_maturity_checked=True,new_neural_fits=0,new_predictions=0,new_acceptance_scores=0,
        independent_test_certified=False)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':main()
