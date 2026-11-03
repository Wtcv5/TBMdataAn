"""D1 read-only provenance audit. No fitting, unit inference, or label filtering."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/outputs'
DEST = OUT / 'physics_first_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    inputs = [OUT/'file_audit.csv', OUT/'schemas.json', OUT/'quarantined_files.csv',
              OUT/'p0/trusted_sources.csv', OUT/'p0/row_exclusions.csv', OUT/'response_transfer_v1/manifest.csv',
              OUT/'twin_operator_transport_v1/query_manifest.csv']
    inputs += sorted((OUT/'canonical').glob('TBM9-*.parquet'))
    inputs += sorted((OUT/'canonical').glob('TBM10-*.parquet'))
    inputs += [OUT/'response_knowledge_v1'/f'{m}_commands.parquet' for m in ['TBM9','TBM10']]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    audit = pd.read_csv(OUT/'file_audit.csv')
    schemas = {s['id']: s for s in json.loads((OUT/'schemas.json').read_text(encoding='utf-8'))}
    trust = pd.read_csv(OUT/'p0/trusted_sources.csv').set_index('source_id')
    quarantine = set(pd.read_csv(OUT/'quarantined_files.csv').file)
    exclusions = pd.read_csv(OUT/'p0/row_exclusions.csv')
    file_rows, values, ratios, states, qualifications, queries = [], [], [], [], [], []
    manifest = pd.read_csv(OUT/'response_transfer_v1/manifest.csv')
    qm = pd.read_csv(OUT/'twin_operator_transport_v1/query_manifest.csv')
    for machine in ['TBM9','TBM10']:
        frames = []
        for path in sorted((OUT/'canonical').glob(f'{machine}-*.parquet')):
            d = pd.read_parquet(path, columns=['time','source_id','F','T','n','v','p'])
            d['row'] = d.groupby('source_id', sort=False).cumcount()
            frames.append(d)
        raw = pd.concat(frames, ignore_index=True)
        for sid, g in raw.groupby('source_id', sort=False):
            fa = audit.iloc[int(sid)]
            assert trust.loc[sid, 'file'].replace('\\','/') == fa.file.replace('\\','/')
            row = dict(machine=machine, source_id=int(sid), file=fa.file, rows=len(g),
                       schema=int(fa.schema), quarantined=fa.file in quarantine,
                       n_state=trust.loc[sid, 'n_state'], units_certified=False,
                       net_cutter_thrust_certified=False, sensor_synchronization_certified=False)
            row.update({f'column_{k}': schemas[int(fa.schema)]['mapping'][k] for k in ['F','T','n','v','p']})
            file_rows.append(row)
        cache = pd.read_parquet(OUT/'response_knowledge_v1'/f'{machine}_commands.parquet')
        missing = raw[['source_id','row']].merge(cache[['source_id','row']],on=['source_id','row'],how='left',indicator=True)
        missing = missing[missing['_merge'].eq('left_only')]
        explained = np.zeros(len(missing),dtype=bool)
        for _, e in exclusions.iterrows():
            explained |= (missing.source_id.eq(e.source_id) & missing.row.between(e.row_start,e.row_end)).to_numpy()
        assert explained.all()
        d = cache.merge(raw.rename(columns={k:k+'_raw' for k in ['F','T','n','v','p']}),
                        on=['source_id','row'], suffixes=('','_raw'), validate='one_to_one')
        assert d.time.eq(d.time_raw).all()
        for k in ['F','T','p']:
            assert np.allclose(d[k], d[k+'_raw'], equal_nan=True)
        v_changed = ~np.isclose(d.v, d.v_raw, equal_nan=True)
        assert (~v_changed | (d.v.isna() & d.source_id.map(trust.status).eq('signal_invalid'))).all()
        bad = ~np.isfinite(d.n_raw) | d.n_raw.lt(0) | d.n_raw.gt(12)
        replacement = (d.v/d.p_raw.where(d.p_raw.gt(0)))
        expected = d.n_raw.where(~bad, replacement.where(replacement.between(0,12)))
        assert np.allclose(d.n, expected, equal_nan=True)
        d['n_reconstructed'] = bad & np.isfinite(d.n)
        d['quarantined'] = d.source_id.map(audit.file.isin(quarantine)).astype(bool)
        core = d[['F_raw','T_raw','n_raw','v_raw']].to_numpy()
        finite = np.isfinite(core).all(axis=1)
        nonnegative = finite & (core >= 0).all(axis=1)
        positive = finite & (core > 0).all(axis=1)
        # Raw quality candidates, not certification of physical magnitudes or geology.
        eligible = positive & d.p0_n_ok & ~d.quarantined & ~d.time_conflict & ~v_changed & ~bad
        d['raw_comparable_candidate'] = eligible
        categories = np.select([~finite, finite & ~nonnegative, positive],
                               ['nonfinite','negative_present','positive_four'], default='zero_present')
        assert len(categories) == len(d)
        for state, count in pd.Series(categories).value_counts().items():
            states.append(dict(machine=machine, state=state, rows=int(count)))
        for scope, mask in [('all_raw', np.ones(len(d), dtype=bool)),
                            ('raw_comparable_candidate',eligible)]:
            for k in ['F','T','n','v','p']:
                x = d.loc[mask,k+'_raw']; good = x[np.isfinite(x)]
                values.append(dict(machine=machine,scope=scope,field=k,rows=len(x),
                    nonfinite=int((~np.isfinite(x)).sum()),negative=int(good.lt(0).sum()),zero=int(good.eq(0).sum()),
                    minimum=float(good.min()),q01=float(good.quantile(.01)),median=float(good.median()),
                    q99=float(good.quantile(.99)),maximum=float(good.max())))
        # A reconstructed n=v/p cannot supply independent closure evidence.
        for scope, base, ncol in [('raw_positive', positive,'n_raw'),
                                ('raw_comparable_candidate',eligible,'n_raw'),
                                ('reconstructed_tautology_only',d.n_reconstructed,'n')]:
            for cutoff in [0,1]:
                mask = base & d.p_raw.gt(0) & d.v_raw.gt(cutoff) & d[ncol].gt(0)
                r = (d.loc[mask,'p_raw']*d.loc[mask,ncol]/d.loc[mask,'v_raw']).replace([np.inf,-np.inf],np.nan).dropna()
                ratios.append(dict(machine=machine,scope=scope,v_numerical_floor=cutoff,rows=len(r),
                    median=float(r.median()),q01=float(r.quantile(.01)),q99=float(r.quantile(.99)),
                    fraction_within_10_percent=float(r.between(.9,1.1).mean()),
                    independent_evidence=False,units_certified=False))
        qualifications.append(dict(machine=machine,raw_rows=len(raw),cache_rows=len(d),
            raw_rows_not_in_cache=len(raw)-len(d),quarantined_cache_rows=int(d.quarantined.sum()),
            raw_positive_four=int(positive.sum()),p0_n_ok_rows=int(d.p0_n_ok.sum()),
            n_reconstructed_rows=int(d.n_reconstructed.sum()),
            v_masked_signal_invalid_rows=int(v_changed.sum()),
            reconstructed_in_p0_n_ok=int((d.n_reconstructed & d.p0_n_ok).sum()),
            raw_comparable_candidate_rows=int(eligible.sum()),
            raw_comparable_with_positive_recorded_p=int((eligible & d.p_raw.gt(0)).sum())))
        if machine == 'TBM9':
            # Same exact original four-observation history; keep every future label.
            for _, q in qm.iterrows():
                r = manifest[(manifest.group == q.group) & (manifest.array_row == q.original_array_row)].iloc[0]
                end = int(r.query_row); h = d.iloc[end-3:end+1]
                assert len(h)==4 and str(h.time.iloc[-1])==q.query_time and str(h.time.iloc[0])==q.history_start
                assert h.source_id.eq(r.source_id).all()
                label = d.iloc[int(r.label_row)]
                assert str(label.time)==q.label_time and np.isclose(label['T'], r.future_T)
                queries.append(dict(group=q.group,array_row=int(q.array_row),candidate_bin=int(q.candidate_bin),
                    source_id=int(r.source_id),query_time=q.query_time,history_start=q.history_start,
                    history_all_raw_candidates=bool(h.raw_comparable_candidate.all()),
                    history_n_reconstructed_rows=int(h.n_reconstructed.sum()),
                    history_positive_recorded_p=bool(h.p_raw.gt(0).all()),
                    future_T_zero=bool(r.future_T==0),future_T=float(r.future_T),
                    common_chainage_certified=False,same_geology_certified=False))
        print(machine, qualifications[-1], flush=True)
    tables = {'file_physical_dictionary':file_rows,'raw_value_audit':values,'penetration_closure':ratios,
              'observable_states':states,'machine_qualification':qualifications,'query_qualification':queries}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(DEST/(name+'.csv'),index=False,encoding='utf-8-sig')
    q = pd.DataFrame(queries)
    coverage = q.groupby('group').agg(windows=('array_row','size'),
        raw_history_candidates=('history_all_raw_candidates','sum'),
        repaired_history_rows=('history_n_reconstructed_rows','sum'),zero_T_labels=('future_T_zero','sum'))
    coverage.to_csv(DEST/'query_coverage.csv',encoding='utf-8-sig')
    assert all(digest(ROOT/p)==h for p,h in hashes.items())
    result = dict(status='passed',stage='D1 internal physical provenance audit; external certification pending',
        neural_fits=0,diagnostic_fits=0,raw_files_modified=0,input_hashes=hashes,
        rows_raw=sum(r['raw_rows'] for r in qualifications),
        rows_joined=sum(r['cache_rows'] for r in qualifications),query_windows=len(q),
        checks=['source-row one-to-one and timestamps','F/T/p cache equality to canonical; v differences are documented signal-invalid masks',
                'n reconstruction reproduced separately','original query history and zero labels retained',
                'input SHA256 unchanged'],
        caveats=['same export row does not prove sensor synchronization',
                 'recorded p may already be a PLC-derived channel',
                 '0..12 is an inherited numerical screen, not a certified rotation limit',
                 'positive four signals do not certify stable rock cutting',
                 'no unit conversion, specific energy, net cutter thrust, or geology labels inferred'])
    (DEST/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(coverage.to_string(),flush=True)


if __name__=='__main__':
    main()
