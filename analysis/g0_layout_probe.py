"""Test normal/one-slot-left guidance layouts using raw head XYZ signatures.

Candidate position interpretation only; no load-curve matching, temporal
interpolation, or changes to existing standardized datasets.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from g0_spatial_probe import ROOT, OUT

DEST = OUT / 'g0_layout_probe'
HEAD = '导向盾首里程'


def signature(a):
    """Broad project-specific numerical plausibility, not a coordinate survey."""
    return (a[:, 0] >= 1e5) & (a[:, 0] <= 1e6) & (a[:, 1] >= 1e6) & (a[:, 1] <= 1e7) & (a[:, 2] >= 100) & (a[:, 2] <= 1e4)


def classify(raw, header):
    n = len(raw)
    accepted, values, xyzs, rings, sizes = [], [], [], [], []
    for shift in [0, -1]:
        def get(name, offset=0):
            if name not in header:
                return np.full(n, np.nan)
            j = header.index(name) + shift + offset
            return pd.to_numeric(raw[header[j]], errors='coerce').to_numpy(float) if 0 <= j < len(header) else np.full(n, np.nan)
        head = get(HEAD)
        xyz = np.column_stack([get('导向盾首X', k) for k in range(3)])
        mid = np.column_stack([get('导向盾中X', k) for k in range(3)])
        size = np.linalg.norm(xyz-mid, axis=1)
        # Position range and coordinate/body geometry provide separate evidence.
        ok = (head >= 1e6) & (head <= 1.1e6) & signature(xyz) & signature(mid) & (size >= 1) & (size <= 100)
        accepted.append(ok)
        values.append(head)
        xyzs.append(xyz)
        rings.append(get('导向掘进环数'))
        sizes.append(size)
    a, b = accepted
    unique_a, unique_b = a & ~b, b & ~a
    mode = np.where(unique_a, 'header', np.where(unique_b, 'left_one', np.where(a & b, 'ambiguous', 'unresolved')))
    position = np.where(unique_a, values[0], np.where(unique_b, values[1], np.nan))
    xyz = np.where(unique_a[:, None], xyzs[0], np.where(unique_b[:, None], xyzs[1], np.nan))
    ring = np.where(unique_a, rings[0], np.where(unique_b, rings[1], np.nan))
    size = np.where(unique_a, sizes[0], np.where(unique_b, sizes[1], np.nan))
    return mode, position, xyz, ring, size


def jumps(d, col):
    dt = d.time.diff().dt.total_seconds()
    linked = dt.gt(0) & dt.le(60) & d.source_id.eq(d.source_id.shift())
    dx = d[col].diff()
    return {'adjacent_steps_over_5m': int((linked & dx.abs().gt(5)).sum()),
            'adjacent_negative_steps': int((linked & dx.lt(0)).sum()),
            'adjacent_steps_about_14m': int((linked & dx.abs().between(13.5, 14.5)).sum())}


def main():
    DEST.mkdir(exist_ok=True)
    fa = pd.read_csv(OUT/'file_audit.csv')
    trust = pd.read_csv(OUT/'p0/trusted_sources.csv')
    excl = pd.read_csv(OUT/'p0/row_exclusions.csv')
    files, summaries, all_data, comparisons, checks = [], [], {}, [], {}
    for machine in ['TBM9','TBM10']:
        parts=[]
        for r in trust[trust.machine.eq(machine) & trust.status.ne('exclude')].itertuples():
            sid=int(r.source_id); audit=fa.iloc[sid]
            path=ROOT/'TBMData/TBMData'/r.file.replace('\\','/')
            header=list(pd.read_csv(path, encoding=audit.encoding, nrows=0).columns)
            tc=next(c for c in ['运行时间-time','时间'] if c in header)
            names={tc,r.col_F,r.col_T,r.col_v,HEAD}
            for name in [HEAD,'导向盾首X','导向盾中X','导向掘进环数']:
                if name in header:
                    j=header.index(name)
                    for k in range(max(0,j-1),min(len(header),j+3)):
                        names.add(header[k])
            raw=pd.read_csv(path,encoding=audit.encoding,usecols=[c for c in header if c in names],low_memory=False)
            mode,pos,xyz,ring,size=classify(raw,header)
            d=pd.DataFrame({'time':pd.to_datetime(raw[tc],errors='coerce'),'source_id':sid,'row':np.arange(len(raw)),
                            'layout':mode,'position_candidate':pos,'position_exported':pd.to_numeric(raw[HEAD],errors='coerce') if HEAD in raw else np.nan,
                            'x_candidate':xyz[:,0],'y_candidate':xyz[:,1],'z_candidate':xyz[:,2],
                            'ring_candidate':ring,'head_middle_distance_candidate':size})
            for k,c in [('F',r.col_F),('T',r.col_T),('v',r.col_v)]:
                d[k]=pd.to_numeric(raw[c],errors='coerce') if c in raw else np.nan
            if r.status=='signal_invalid': d['v']=np.nan
            keep=d.time.notna()
            for e in excl[excl.source_id.eq(sid)].itertuples():
                keep &= ~d.row.between(e.row_start,e.row_end)
            d=d[keep].copy()
            counts=d.layout.value_counts()
            files.append(dict(machine=machine,source_id=sid,file=r.file,schema=audit['schema'],rows=len(d),
                              **{k:int(counts.get(k,0)) for k in ['header','left_one','ambiguous','unresolved']}))
            parts.append(d)
        d=pd.concat(parts,ignore_index=True).sort_values(['time','source_id','row'],kind='stable').reset_index(drop=True)
        # No dedup needed for candidate comparisons; conflict flags remain visible.
        d['time_conflict']=d.time.duplicated(keep=False)
        d.to_parquet(DEST/f'{machine}_position_candidates.parquet',index=False)
        counts=d.layout.value_counts()
        r=dict(machine=machine,rows=len(d),**{k:int(counts.get(k,0)) for k in ['header','left_one','ambiguous','unresolved']})
        r.update({'raw_'+k:v for k,v in jumps(d,'position_exported').items()})
        r.update({'candidate_'+k:v for k,v in jumps(d,'position_candidate').items()})
        r['candidate_head_middle_distance_median']=d.head_middle_distance_candidate.median()
        dt=d.time.diff().dt.total_seconds()
        matched=dt.gt(0)&dt.le(60)&d.source_id.eq(d.source_id.shift())&d.position_candidate.notna()&d.position_candidate.shift().notna()
        dr=d.position_exported.diff();dc=d.position_candidate.diff()
        comparisons.append(dict(machine=machine,same_endpoint_intervals=int(matched.sum()),
                                raw_steps_over5=int((matched&dr.abs().gt(5)).sum()),
                                candidate_steps_over5=int((matched&dc.abs().gt(5)).sum()),
                                raw_steps_about14=int((matched&dr.abs().between(13.5,14.5)).sum()),
                                candidate_steps_about14=int((matched&dc.abs().between(13.5,14.5)).sum())))
        assert len(d)==sum(z['rows'] for z in files if z['machine']==machine)
        assert d.loc[d.layout.eq('unresolved'),'position_candidate'].isna().all()
        checks[machine]='row reconciliation and unresolved masking passed'
        summaries.append(r);all_data[machine]=d
        print(machine,json.dumps(r),flush=True)
    f=pd.DataFrame(files)
    f.to_csv(DEST/'file_layout_counts.csv',index=False,encoding='utf-8-sig')
    f.groupby(['machine','schema'])[['rows','header','left_one','ambiguous','unresolved']].sum().to_csv(DEST/'schema_layout_counts.csv',encoding='utf-8-sig')
    pd.DataFrame(summaries).to_csv(DEST/'machine_layout_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(comparisons).to_csv(DEST/'same_endpoint_comparison.csv',index=False,encoding='utf-8-sig')
    (DEST/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    results=[]
    for width in [5,20,50]:
        bins={}
        for m,d in all_data.items():
            ok=(d[['F','T','v']]>0).all(axis=1)&d.position_candidate.notna()&~d.time_conflict
            g=d[ok].copy();g['bin_id']=np.floor(g.position_candidate/width).astype('int64')
            bins[m]=g.groupby('bin_id').agg(first_observed=('time','min'),last_observed=('time','max'),rows=('time','size')).add_prefix(m+'_')
        pair=bins['TBM9'].join(bins['TBM10'],how='inner')
        lead=(pair.TBM10_first_observed-pair.TBM9_first_observed).dt.total_seconds()/86400
        pair['first_observation_lead_days_9_before_10']=lead
        pair.to_csv(DEST/f'candidate_overlap_{width}m.csv',encoding='utf-8-sig')
        results.append(dict(bin_width_m=width,both_observed_bins=len(pair),nominal_bin_width_sum_m=len(pair)*width,
                            tbm9_first_earlier_bins=int(lead.gt(0).sum()),tbm10_first_earlier_bins=int(lead.lt(0).sum())))
    pd.DataFrame(results).to_csv(DEST/'candidate_overlap_summary.csv',index=False,encoding='utf-8-sig')
    config=dict(layout_candidates=[0,-1],head_range=[1e6,1.1e6],x_range=[1e5,1e6],y_range=[1e6,1e7],z_range=[100,1e4],
                head_middle_distance_range=[1,100],rule='Accept only one plausible layout; no temporal smoothing',
                limitations=['Numerical signature, not surveyed coordinate validation','Remaining integer head resolution not repaired',
                             'Position field/XYZ shifts tested; other raw signal fields not repaired',
                             'Overlap does not establish complete archive maturity or independent ground correspondence'])
    (DEST/'layout_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(pd.DataFrame(results).to_string(index=False),flush=True)


if __name__=='__main__': main()
