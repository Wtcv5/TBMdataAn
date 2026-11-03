"""Read-only raw spatial feasibility probe; no interpolation or learned alignment.

Applies P0 file/row exclusions, retains provenance. Output is exploratory and
does not certify common geographic coordinates or online archive availability.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/outputs'
DEST = OUT / 'g0_spatial_probe'
COUNTERS = ['导向盾首里程', '导向盾中里程', '导向盾尾里程', '导向掘进环数']


def summarize(d, machine):
    active = (d[['F', 'T', 'v']] > 0).all(axis=1)
    pos = d[COUNTERS[0]].where(d[COUNTERS[0]].between(1e6, 1.1e6))
    dt = d.time.diff().dt.total_seconds()
    linked = dt.gt(0) & dt.le(60) & d.source_id.eq(d.source_id.shift())
    moving = linked & active & active.shift(fill_value=False)
    dx = pos.diff()
    valid_speed = d.v.between(0, 200) & d.v.shift().between(0, 200)
    distance = ((d.v + d.v.shift()) / 2 * dt / 60000).where(moving & valid_speed, 0)
    stationary = moving & pos.notna() & pos.shift().notna() & dx.eq(0)
    run_id = (~(linked & pos.eq(pos.shift()))).cumsum()
    frozen_advance = distance.where(stationary, 0).groupby(run_id).sum()
    middle = d[COUNTERS[1]].where(d[COUNTERS[1]].between(1e6, 1.1e6))
    tail = d[COUNTERS[2]].where(d[COUNTERS[2]].between(1e6, 1.1e6))
    r = dict(machine=machine, rows=len(d), active_F_T_v_rows=int(active.sum()),
             conflicting_timestamp_rows=int(d.time.duplicated(keep=False).sum()),
             head_valid_rows=int(pos.notna().sum()), head_min=pos.min(), head_max=pos.max(),
             head_unique=int(pos.nunique()), active_head_unique=int(pos[active].nunique()),
             linked_active_intervals=int(moving.sum()),
             linked_active_position_unchanged_share=float(stationary.sum() / moving.sum()) if moving.sum() else None,
             speed_integral_m=float(distance.sum()),
             speed_integral_under_unchanged_position_m=float(distance.where(stationary, 0).sum()),
             largest_unchanged_position_speed_integral_m=float(frozen_advance.max()),
             linked_head_negative_steps=int((linked & dx.lt(0)).sum()),
             linked_head_steps_over_5m=int((linked & dx.abs().gt(5)).sum()),
             middle_valid_rows=int(middle.notna().sum()), tail_valid_rows=int(tail.notna().sum()),
             head_minus_middle_median=float((pos-middle).median()),
             head_minus_middle_unique=int((pos-middle).nunique()))
    return r, active, pos


def main():
    DEST.mkdir(exist_ok=True)
    fa = pd.read_csv(OUT / 'file_audit.csv')
    trust = pd.read_csv(OUT / 'p0/trusted_sources.csv')
    exclusions = pd.read_csv(OUT / 'p0/row_exclusions.csv')
    summaries, file_rows, machines = [], [], {}
    for machine in ['TBM9', 'TBM10']:
        parts = []
        sources = trust[trust.machine.eq(machine) & trust.status.ne('exclude')]
        for r in sources.itertuples():
            sid = int(r.source_id)
            audit = fa.iloc[sid]
            cols = {'F': r.col_F, 'T': r.col_T, 'v': r.col_v}
            path = ROOT / 'TBMData/TBMData' / r.file.replace('\\', '/')
            header = pd.read_csv(path, encoding=audit.encoding, nrows=0).columns
            tc = next(c for c in ['运行时间-time', '时间'] if c in header)
            use = [tc] + [c for c in cols.values() if c in header] + [c for c in COUNTERS if c in header]
            raw = pd.read_csv(path, usecols=list(dict.fromkeys(use)), encoding=audit.encoding, low_memory=False)
            d = pd.DataFrame({'time': pd.to_datetime(raw[tc], errors='coerce'), 'source_id': sid,
                              'row': np.arange(len(raw)), 'status': r.status})
            for k, c in {**cols, **{c: c for c in COUNTERS}}.items():
                d[k] = pd.to_numeric(raw[c], errors='coerce') if c in raw else np.nan
            # P0 declares speed invalid in these files; position is still inspected.
            if r.status == 'signal_invalid':
                d['v'] = np.nan
            keep = d.time.notna()
            for e in exclusions[exclusions.source_id.eq(sid)].itertuples():
                keep &= ~d.row.between(e.row_start, e.row_end)
            d = d[keep].copy()
            a = (d[['F','T','v']] > 0).all(axis=1)
            file_rows.append(dict(machine=machine, source_id=sid, file=r.file, status=r.status,
                                  rows=len(d), time_min=d.time.min(), time_max=d.time.max(),
                                  active_rows=int(a.sum()), head_unique=int(d[COUNTERS[0]].nunique()),
                                  active_head_unique=int(d.loc[a, COUNTERS[0]].nunique())))
            parts.append(d)
        d = pd.concat(parts, ignore_index=True).sort_values(['time','source_id','row'], kind='stable')
        d = d.drop_duplicates(['time','F','T','v'] + COUNTERS).reset_index(drop=True)
        r, active, pos = summarize(d, machine)
        summaries.append(r)
        # Timestamp conflicts remain in quality counts, never enter candidate arrival bins.
        ok = active & pos.notna() & ~d.time.duplicated(keep=False)
        g = d.loc[ok, ['time','source_id','row','F','T','v']].copy()
        g['position_exported'] = pos[ok]
        g.to_parquet(DEST / f'{machine}_position_observations.parquet', index=False)
        machines[machine] = g
        print(machine, 'files', len(sources), 'rows', len(d), flush=True)
    pd.DataFrame(summaries).to_csv(DEST/'machine_quality.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(file_rows).to_csv(DEST/'file_quality.csv', index=False, encoding='utf-8-sig')
    overlap = []
    for width in [5, 20, 50]:
        bins = {}
        for machine, g in machines.items():
            g = g.assign(bin_id=np.floor(g.position_exported / width).astype('int64'))
            b = g.groupby('bin_id').agg(first_observed=('time','min'), last_observed=('time','max'),
                                       rows=('time','size'), observed_positions=('position_exported','nunique'))
            bins[machine] = b.add_prefix(machine+'_')
        pair = bins['TBM9'].join(bins['TBM10'], how='inner')
        pair['first_observation_lead_days_9_before_10'] = (pair.TBM10_first_observed-pair.TBM9_first_observed).dt.total_seconds()/86400
        pair.to_csv(DEST/f'candidate_overlap_{width}m.csv', encoding='utf-8-sig')
        lead = pair.first_observation_lead_days_9_before_10
        overlap.append(dict(bin_width_m=width, both_observed_bins=len(pair),
                            nominal_sum_of_bin_widths_m=len(pair)*width,
                            tbm9_first_earlier_bins=int(lead.gt(0).sum()),
                            tbm10_first_earlier_bins=int(lead.lt(0).sum()),
                            first_observation_lead_days_9_before_10_median=lead.median()))
    pd.DataFrame(overlap).to_csv(DEST/'candidate_overlap_summary.csv', index=False, encoding='utf-8-sig')
    config = dict(machines=['TBM9','TBM10'], position_field=COUNTERS[0],
                  plausible_position_band=[1e6,1.1e6], exploratory_bin_widths_m=[5,20,50],
                  exclusions='P0 file and row exclusions; not original bilateral quarantine',
                  active_definition='F,T,v positive; n not used, not final model eligibility',
                  speed_check='trapezoid v * dt / 60000, assumed mm/min; dt<=60, same file, both active, v<=200',
                  limitations=['Exported position not independently georeferenced',
                               'Observed bins do not prove continuous spatial coverage',
                               'First observation is not completion or online archive maturity',
                               'Quality and overlap are retrospective diagnostics, not online sample filters',
                               'No position interpolation or inferred geographic correction'])
    (DEST/'probe_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(pd.DataFrame(overlap).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
