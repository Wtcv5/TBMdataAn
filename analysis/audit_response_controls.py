"""Audit actual command columns before exploring operational-response transfer."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/outputs';DEST=OUT/'response_knowledge_v1'
COMMANDS={'n_set':'刀盘给定转速','v_set':'推进给定速度','pressure_set':'推进压力设定'}


def main():
    started=time.perf_counter();DEST.mkdir(exist_ok=True)
    latest=json.loads((ROOT/'_backups/LATEST.json').read_text());assert latest['status']=='verified'
    audit=pd.read_csv(OUT/'file_audit.csv');trust=pd.read_csv(OUT/'p0/trusted_sources.csv');files=[];summaries=[];queries=[];lag=[]
    mf=pd.read_csv(OUT/'engineering_transfer_v1/query_manifest.csv',parse_dates=['query_time','source_maturity','label_maturity'])
    last_source_query=mf.groupby('bin_id').source_maturity.first()
    config=json.loads((OUT/'engineering_transfer_v1/data_config.json').read_text());vstart=pd.Timestamp(config['validation_start']);estart=pd.Timestamp(config['evaluation_start'])
    inputs=[OUT/'file_audit.csv',OUT/'p0/trusted_sources.csv',OUT/'engineering_transfer_v1/query_manifest.csv']
    input_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    for machine in ['TBM10','TBM9']:
        layout_path=OUT/'g0_layout_probe'/f'{machine}_position_candidates.parquet'
        input_hashes[str(layout_path.relative_to(ROOT))]=hashlib.sha256(layout_path.read_bytes()).hexdigest()
        d=pd.read_parquet(layout_path,columns=['time','source_id','row','position_candidate','F','T','v','time_conflict'])
        core=[]
        for path in sorted((OUT/'canonical').glob(f'{machine}-*.parquet')):
            input_hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
            g=pd.read_parquet(path,columns=['source_id','time','n','p']);g['row']=g.groupby('source_id',sort=False).cumcount();core.append(g)
        d=d.merge(pd.concat(core,ignore_index=True),on=['source_id','row'],suffixes=('','_core'),validate='one_to_one');assert d.time.eq(d.time_core).all();d=d.drop(columns='time_core')
        bad=~np.isfinite(d.n)|d.n.lt(0)|d.n.gt(12);vp=d.v/d.p.where(d.p>0);d['n']=d.n.where(~bad,vp.where(vp.between(0,12)))
        d['core_valid']=np.isfinite(d[['F','T','n','v']]).all(axis=1)&d[['F','T','n','v']].ge(0).all(axis=1)&~d.time_conflict
        d['running']=d.core_valid&d[['F','T','n','v']].gt(0).all(axis=1)
        for name in COMMANDS:d[name]=np.nan
        d['p0_n_ok']=False
        for number,(sid,indices) in enumerate(d.groupby('source_id',sort=True).groups.items(),1):
            record=trust[trust.source_id.eq(sid)].iloc[0];fa=audit.iloc[int(sid)];path=ROOT/'TBMData/TBMData'/record.file.replace('\\','/')
            header=pd.read_csv(path,encoding=fa.encoding,nrows=0).columns;timecol=next(c for c in ['运行时间-time','时间'] if c in header)
            use=[timecol]+[c for c in COMMANDS.values() if c in header]
            data=pd.read_csv(path,encoding=fa.encoding,usecols=use,low_memory=False)
            positions=d.loc[indices,'row'].to_numpy(dtype=int);g=data.iloc[positions]
            assert np.array_equal(pd.to_datetime(g[timecol],errors='coerce').to_numpy(),d.loc[indices,'time'].to_numpy())
            for key,col in COMMANDS.items():
                if col in data:d.loc[indices,key]=pd.to_numeric(g[col],errors='coerce').to_numpy()
            ok=record.n_state=='ok';d.loc[indices,'p0_n_ok']=ok
            files.append(dict(machine=machine,source_id=int(sid),file=record.file,schema=int(fa.schema),rows=len(indices),p0_n_state=record.n_state,
                              n_set_column=COMMANDS['n_set'] in header,v_set_column=COMMANDS['v_set'] in header,pressure_column=COMMANDS['pressure_set'] in header,
                              raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            if number%50==0:print(machine,'files',number,'elapsed',round(time.perf_counter()-started,1),flush=True)
        # This is candidate qualification, not a certification of command semantics.
        numeric=np.isfinite(d[['n_set','v_set']]).all(axis=1)&d.n_set.between(0,12)&d.v_set.ge(0)
        d['command_candidate']=d.p0_n_ok&numeric&d.core_valid
        d=d.sort_values(['time','source_id','row'],kind='stable').reset_index(drop=True)
        d.to_parquet(DEST/f'{machine}_commands.parquet',index=False)
        for name in COMMANDS:
            for scope,selected in [('all',d),('running',d[d.running]),('qualified_running',d[d.running&d.command_candidate])]:
                x=selected[name];finite=x[np.isfinite(x)]
                summaries.append(dict(machine=machine,field=name,scope=scope,rows=len(x),finite=int(len(finite)),negative=int(finite.lt(0).sum()),zero=int(finite.eq(0).sum()),
                                      median=float(finite.median()),p01=float(finite.quantile(.01)),p99=float(finite.quantile(.99)),minimum=float(finite.min()),maximum=float(finite.max())))
        # Only query-past target history and already-completed source archives
        # are audited for future model input eligibility.
        times=d.time.to_numpy(dtype='datetime64[ns]')
        for i,r in mf.iterrows():
            if machine=='TBM9':
                q=np.datetime64(r.query_time);start=np.searchsorted(times,q-np.timedelta64(300,'s'),'left');end=np.searchsorted(times,q,'right')
                g=d.iloc[start:end];g=g[g.source_id.eq(d.source_id.iloc[end-1])&g.core_valid];g=g.iloc[-32:]
                window='target_history'
            else:
                g=d[d.position_candidate.ge(r.bin_id*5)&d.position_candidate.lt((r.bin_id+1)*5)&d.time.le(r.source_maturity)&d.running]
                # Source-only first-passage cell bounds, no later revisit rows.
                ep=pd.read_csv(OUT/'g0_geometry_availability/TBM10_cell_episodes_5m.csv',index_col='bin_id',parse_dates=['entry_time','completion_time'])
                e=ep.loc[r.bin_id];g=g[g.time.ge(e.entry_time)&g.time.lt(e.completion_time)]
                window='source_archive'
            queries.append(dict(query_index=i,bin_id=r.bin_id,split=r.split,machine=machine,window=window,rows=len(g),
                                candidate_command_rows=int(g.command_candidate.sum()),candidate_fraction=float(g.command_candidate.mean()) if len(g) else 0,
                                all_rows_candidate=bool(len(g)>0 and g.command_candidate.all()),
                                known_problem_rows=int((~g.p0_n_ok).sum())))
        # Training-only descriptive conditional response screen. Future target
        # values here are labels for a one-observation response diagnostic only.
        dt=d.time.diff().dt.total_seconds();linked=dt.gt(0)&dt.le(60)&d.source_id.eq(d.source_id.shift())
        active=d.running&d.running.shift(fill_value=False)&d.command_candidate&d.command_candidate.shift(fill_value=False)&linked
        before=d.time.lt(vstart);chosen=active&before
        z=d[['n_set','v_set','F','T']];ln=np.log1p(z.where(z.ge(0)));delta=ln.diff()
        for field in ['n_set','v_set','F']:
            x=delta.loc[chosen,field];y=delta.loc[chosen,'T'];lag.append(dict(machine=machine,scope='training_only_linked_running',field=field,
                    pairs=int(chosen.sum()),command_delta_std=float(x.std()),torque_delta_std=float(y.std()),same_interval_delta_correlation=float(x.corr(y))))
        print(machine,'rows',len(d),'candidate_running',int((d.running&d.command_candidate).sum()),flush=True)
    pd.DataFrame(files).to_csv(DEST/'command_file_audit.csv',index=False)
    pd.DataFrame(summaries).to_csv(DEST/'command_value_summary.csv',index=False);q=pd.DataFrame(queries);q.to_csv(DEST/'query_command_coverage.csv',index=False)
    coverage=q.groupby(['machine','split']).agg(queries=('query_index','size'),all_rows_candidate=('all_rows_candidate','sum'),median_candidate_fraction=('candidate_fraction','median'));coverage.to_csv(DEST/'coverage_summary.csv')
    pd.DataFrame(lag).to_csv(DEST/'training_response_screen.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in input_hashes.items())
    result=dict(status='completed',backup=latest['backup'],input_hashes=input_hashes,source_files=len(files),
                candidate_rule='P0 n_state ok, finite nonnegative commands, n_set within prior0..12 plausibility range, valid core row; still requires command-semantic verification',
                research_object='Empirical command/load-conditioned torque response, not geological truth or identified causal control law',
                leakage_boundary='Target query-past history and source already-completed cell; no future target commands admitted',
                limitations=['Observed commands may be operator/endogenous decisions','P0 n_state ok does not independently certify command fields','Training delta correlations are descriptive, not response causality','Shifted/suspect fields are not repaired from target predictions'])
    (DEST/'audit_config.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(coverage.to_string());print(pd.DataFrame(lag).to_string(index=False),flush=True)


if __name__=='__main__':main()
