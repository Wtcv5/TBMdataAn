"""Reconcile command candidates, temporal eligibility and backup provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_response_controls import ROOT, OUT, DEST


def main():
    cfg=json.loads((DEST/'audit_config.json').read_text())
    backup=ROOT/'_backups/LATEST.json';snapshot=json.loads(backup.read_text());assert snapshot['status']=='verified'
    manifest=pd.read_json(Path(snapshot['backup'])/'manifest.jsonl',lines=True)
    saved=manifest.set_index('source_relative').sha256.to_dict()
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    for path in [OUT/'engineering_transfer_v1/data_config.json']+[OUT/'g0_geometry_availability'/f'{m}_cell_episodes_5m.csv' for m in ['TBM9','TBM10']]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==saved[str(path.relative_to(ROOT))]
    files=pd.read_csv(DEST/'command_file_audit.csv');assert not files.source_id.duplicated().any()
    for r in files.itertuples():
        relative=str(Path('TBMData/TBMData')/r.file.replace('\\','/'))
        assert saved[relative]==r.raw_sha256
    mf=pd.read_csv(OUT/'engineering_transfer_v1/query_manifest.csv',parse_dates=['query_time','source_maturity'])
    qc=pd.read_csv(DEST/'query_command_coverage.csv');assert len(qc)==len(mf)*2
    rows=0;queries=0
    for machine in ['TBM9','TBM10']:
        d=pd.read_parquet(DEST/f'{machine}_commands.parquet')
        candidate=d.p0_n_ok&np.isfinite(d[['n_set','v_set']]).all(axis=1)&d.n_set.between(0,12)&d.v_set.ge(0)&d.core_valid
        assert np.array_equal(candidate,d.command_candidate)
        original=pd.read_parquet(OUT/'g0_layout_probe'/f'{machine}_position_candidates.parquet',columns=['source_id','row','time'])
        merged=d[['source_id','row','time']].merge(original,on=['source_id','row'],suffixes=('','_original'),validate='one_to_one')
        assert len(merged)==len(original) and merged.time.eq(merged.time_original).all()
        times=d.time.to_numpy(dtype='datetime64[ns]')
        episodes=pd.read_csv(OUT/'g0_geometry_availability'/f'{machine}_cell_episodes_5m.csv',index_col='bin_id',parse_dates=['entry_time','completion_time'])
        for r in qc[qc.machine.eq(machine)].itertuples():
            q=mf.loc[r.query_index]
            if machine=='TBM9':
                t=np.datetime64(q.query_time);end=np.searchsorted(times,t,'right');start=np.searchsorted(times,t-np.timedelta64(300,'s'),'left')
                g=d.iloc[start:end];g=g[g.source_id.eq(d.source_id.iloc[end-1])&g.core_valid].iloc[-32:]
                assert g.time.le(q.query_time).all()
            else:
                ep=episodes.loc[q.bin_id];g=d[d.position_candidate.ge(q.bin_id*5)&d.position_candidate.lt((q.bin_id+1)*5)&d.running&d.time.ge(ep.entry_time)&d.time.lt(ep.completion_time)]
                assert g.time.le(q.source_maturity).all() and q.source_maturity<=q.query_time
            assert len(g)==r.rows and int(g.command_candidate.sum())==r.candidate_command_rows
            assert bool(len(g)>0 and g.command_candidate.all())==r.all_rows_candidate;queries+=1
        rows+=len(d)
    result=dict(status='passed',files_hash_matched_to_verified_backup=len(files),cache_rows_reconciled=rows,query_windows_recomputed=queries,
                input_hashes_unchanged=True,command_qualification_recomputed=True,no_future_target_commands=True,
                candidate_semantics_only=True)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':
    main()
