"""D2 history-only numerical regime audit and lineage-preserving probe inputs."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'outputs'
DEST=OUT/'physics_first_v1'


def load(machine):
    d=pd.read_parquet(OUT/'response_knowledge_v1'/f'{machine}_commands.parquet')
    rows=[]
    for path in sorted((OUT/'canonical').glob(f'{machine}-*.parquet')):
        g=pd.read_parquet(path,columns=['source_id','n','p','v'])
        g['row']=g.groupby('source_id',sort=False).cumcount();rows.append(g)
    d=d.merge(pd.concat(rows),on=['source_id','row'],suffixes=('','_raw'),validate='one_to_one')
    audit=pd.read_csv(OUT/'file_audit.csv');quarantine=set(pd.read_csv(OUT/'quarantined_files.csv').file)
    d['raw_ok']=d.p0_n_ok & ~d.time_conflict & ~d.source_id.map(audit.file.isin(quarantine))
    d['raw_ok'] &= np.isfinite(d[['F','T','n_raw','v_raw','p_raw']]).all(axis=1)
    d['raw_ok'] &= d[['F','T','n_raw','v_raw','p_raw']].gt(0).all(axis=1)&d.n_raw.le(12)&d.v.notna()
    return d


def extract(d,mf):
    history=[];physical=[];delta=[];valid=[];current=[];truth=[];starts=[];maturity=[];bins=[];rates=[]
    for _,r in mf.iterrows():
        h=d.iloc[int(r.query_row)-3:int(r.query_row)+1]
        assert len(h)==4 and str(h.time.iloc[-1])==str(r.query_time)
        assert str(h.time.iloc[0])==str(r.history_start) and h.source_id.eq(r.source_id).all()
        cur=h.iloc[-1];label=d.iloc[int(r.label_row)]
        assert str(label.time)==str(r.label_time) and np.isclose(label['T'],r.future_T)
        logs=np.log1p(h[['F','T','n_raw','v_raw']].clip(lower=0).to_numpy(float))
        dt=h.time.diff().dt.total_seconds().to_numpy()[1:]
        rate=np.abs(np.diff(logs,axis=0)/dt[:,None]*20)
        physical.append(np.log1p([cur.F,cur.p_raw,cur.n_raw]))
        history.append(np.r_[logs[-1],(logs[-1]-logs[0])/max(dt.sum(),1)*20,dt/20])
        rates.append(rate.max(0));current.append(float(cur['T']));truth.append(float(label['T']))
        delta.append(np.log1p(label['T'])-np.log1p(cur['T']))
        valid.append(bool(h.raw_ok.all() and np.all((dt>0)&(dt<=60))))
        starts.append(pd.Timestamp(r.history_start).timestamp());maturity.append(pd.Timestamp(r.label_time).timestamp())
        bins.append(int(np.floor(cur.position_candidate/5)) if np.isfinite(cur.position_candidate) else -1)
    return dict(history=np.array(history),physical=np.array(physical),delta=np.array(delta),valid=np.array(valid),
        current=np.array(current),truth=np.array(truth),start=np.array(starts),maturity=np.array(maturity),
        bins=np.array(bins),rate=np.array(rates))


def main():
    source=load('TBM10');target=load('TBM9')
    original=pd.read_csv(OUT/'response_transfer_v1/manifest.csv')
    sm=original[original.group.eq('source_train')].sort_values('array_row').reset_index(drop=True)
    qm=pd.read_csv(OUT/'twin_operator_transport_v1/query_manifest.csv')
    tm=qm.merge(original,left_on=['group','original_array_row'],right_on=['group','array_row'],suffixes=('','_original'),validate='one_to_one')
    # Keep explicit original rows and the canonical query order.
    tm=tm.sort_values('array_row').reset_index(drop=True)
    # Merge suffixed times are identical by construction.
    a=extract(source,sm)
    tm2=tm.rename(columns={'candidate_bin':'unused_candidate_bin'})
    b=extract(target,tm2)
    assert np.array_equal(b['bins'],qm.candidate_bin.to_numpy())
    lineage=pd.read_csv(OUT/'twin_operator_transport_v1/archive_lineage.csv')
    am=lineage.rename(columns={'bin_id':'candidate_bin'}).copy()
    am['query_time']=[str(source.time.iloc[int(i)]) for i in am.query_row]
    am['source_id']=[int(source.source_id.iloc[int(i)]) for i in am.query_row]
    am['future_T']=[float(source['T'].iloc[int(i)]) for i in am.label_row]
    c=extract(source,am)
    cutoff=b['start'].min()
    fit=a['valid'] & (a['maturity']<cutoff)
    assert fit.sum()>=100
    limits=np.quantile(a['physical'][fit],.995,axis=0)
    lower=np.quantile(a['physical'][fit],.005,axis=0)
    rate_limit=np.quantile(a['rate'][fit],.75,axis=0)
    rows=[]
    for name,z,m in [('source',a,sm),('query',b,qm),('archive',c,am)]:
        z['in_range']=((z['physical']>=lower)&(z['physical']<=limits)).all(1)
        z['slow']=z['valid'] & z['in_range'] & (z['rate']<=rate_limit).all(1)
        for i in range(len(m)):
            group=m.group.iloc[i] if 'group' in m else 'source_archive'
            rows.append(dict(kind=name,array_row=i,group=group,candidate_bin=int(z['bins'][i]),
                raw_valid=bool(z['valid'][i]),within_source_training_range=bool(z['in_range'][i]),
                slow_history_candidate=bool(z['slow'][i]),future_T_zero=bool(z['truth'][i]==0)))
    np.savez_compressed(DEST/'physical_inputs.npz',**{f'{name}_{k}':v for name,z in [('source',a),('query',b),('archive',c)] for k,v in z.items()},source_fit=fit)
    states=pd.DataFrame(rows);states.to_csv(DEST/'history_regimes.csv',index=False)
    coverage=states.groupby(['kind','group']).agg(rows=('array_row','size'),raw_valid=('raw_valid','sum'),
        slow=('slow_history_candidate','sum'),future_zero=('future_T_zero','sum')).reset_index()
    coverage.to_csv(DEST/'history_regime_coverage.csv',index=False)
    config=dict(stage='D2 numerical regime audit completed; external physical/space certification unresolved',
        fit_rows=int(fit.sum()),fit_cutoff_unix=float(cutoff),fit_latest_maturity=float(a['maturity'][fit].max()),
        range_features=['log1p F','log1p recorded p','log1p raw n'],range_lower=lower.tolist(),range_upper=limits.tolist(),
        rate_features=['F','T','raw n','raw v'],rate_limit=rate_limit.tolist(),
        rule='Slow candidate: raw-valid four-row history; F,p,n inside .005..995 quantiles of source fitting period; every absolute log change scaled to20s <=source fitting75th percentile. No label-based filtering.',
        caveat='Numerical low-variation candidate, not stable rock-cutting truth; quantile choices are diagnostic rules, not new physics or trainable mechanism.',
        units='unconfirmed; only record-scale/log-scale empirical comparisons',neural_fits=0,
        hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [DEST/'physical_inputs.npz',DEST/'history_regimes.csv']})
    (DEST/'regime_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(coverage.to_string(index=False));print('source fitting before earliest target history',int(fit.sum()),flush=True)


if __name__=='__main__':main()
