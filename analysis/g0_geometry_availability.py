"""Geometry diagnostics and chronological candidate archive accounting.

Uses candidate guidance layouts, not certified coordinates. All thresholds are
exploratory QC settings. Does not generate final modelling train/test samples.
"""
import json
import numpy as np
import pandas as pd
from g0_layout_probe import OUT

DEST=OUT/'g0_geometry_availability'


def episodes(d,width):
    """Close a cell on its first observed upper-bound crossing; never use later revisits."""
    d=d[d.position_candidate.notna() & ~d.time_conflict].reset_index(drop=True)
    p=d.position_candidate.to_numpy();t=d.time.to_numpy()
    frontier=np.maximum.accumulate(p)
    cell=np.floor(p/width).astype('int64')
    active=(d[['F','T','v']]>0).all(axis=1).to_numpy()
    rows=[]
    for key,idx in pd.Series(np.arange(len(d))).groupby(cell):
        ix=idx.to_numpy();first=int(ix[0]);upper=(key+1)*width
        end=int(np.searchsorted(frontier,upper,side='left'))
        if end<=first:
            rows.append(dict(bin_id=key,entry_time=t[first],status='first_seen_after_prior_upper_crossing',
                             query_time=pd.NaT,completion_time=pd.NaT,active_rows=0,active_positions=0))
            continue
        inside=ix[ix<end]
        ai=inside[active[inside]]
        complete=end<len(d)
        gap=(t[end]-t[end-1])/np.timedelta64(1,'s') if complete and end else np.nan
        step=p[end]-p[end-1] if complete and end else np.nan
        same=bool(d.source_id.iloc[end]==d.source_id.iloc[end-1]) if complete and end else False
        # This certifies only a locally observed crossing under the assumed position.
        bounded=bool(complete and same and gap>0 and gap<=60 and step>0 and step<=2 and cell[end-1]==key)
        rows.append(dict(bin_id=key,entry_time=t[first],status='closed' if complete else 'not_closed',
                         query_time=t[ai[0]] if len(ai) else pd.NaT,
                         completion_time=t[end] if complete else pd.NaT,
                         closure_gap_s=gap,closure_step_m=step,bounded_crossing=bounded,
                         active_rows=len(ai),active_positions=len(np.unique(p[ai])),
                         active_position_fraction=len(np.unique(p[ai]))/width,
                         F_mean=float(d.F.iloc[ai].mean()) if len(ai) else np.nan,
                         T_mean=float(d['T'].iloc[ai].mean()) if len(ai) else np.nan,
                         source_ids=';'.join(map(str,sorted(d.source_id.iloc[inside].unique())))))
    return pd.DataFrame(rows)


def availability(target,source,min_fraction):
    """Count support labels that matured before each target first active entry."""
    good=lambda z: z.completion_time.notna() & z.bounded_crossing.fillna(False).astype(bool) & z.active_position_fraction.ge(min_fraction)
    joint=target.add_prefix('target_').join(source.add_prefix('source_'),how='inner')
    mature=joint[good(target).reindex(joint.index,fill_value=False)&good(source).reindex(joint.index,fill_value=False)]
    support_times=pd.concat([mature.target_completion_time,mature.source_completion_time],axis=1).max(axis=1).sort_values().to_numpy(dtype='datetime64[ns]')
    query=target[target.query_time.notna()].add_prefix('target_').join(source.add_prefix('source_'),how='left')
    source_ok=good(source).reindex(query.index,fill_value=False)
    query['source_archive_ready']=source_ok & query.source_completion_time.le(query.target_query_time)
    query['target_label_eligible']=good(target).reindex(query.index,fill_value=False)
    query['mature_support_count']=np.searchsorted(support_times,query.target_query_time.to_numpy(dtype='datetime64[ns]'),side='right')
    query['archive_lead_days']=(query.target_query_time-query.source_completion_time).dt.total_seconds()/86400
    return query


def main():
    DEST.mkdir(exist_ok=True)
    data={m:pd.read_parquet(OUT/'g0_layout_probe'/f'{m}_position_candidates.parquet') for m in ['TBM9','TBM10']}
    geo={}; summaries=[]
    for m,d in data.items():
        g=d[d.position_candidate.notna()].copy()
        delta=g.position_candidate-g.ring_candidate
        summaries.append(dict(machine=m,rows=len(g),head_minus_ring_min=delta.min(),head_minus_ring_max=delta.max(),
                              head_minus_ring_span=delta.max()-delta.min(),head_minus_ring_median=delta.median()))
        g['bin_id']=np.floor(g.position_candidate/20).astype('int64')
        geo[m]=g.groupby('bin_id').agg(head=('position_candidate','median'),x=('x_candidate','median'),y=('y_candidate','median'),z=('z_candidate','median'),
                                       first_time=('time','min'),last_time=('time','max'),source_ids=('source_id',lambda x:';'.join(map(str,sorted(x.unique())))))
    pd.DataFrame(summaries).to_csv(DEST/'head_ring_dependence.csv',index=False,encoding='utf-8-sig')
    pair=geo['TBM9'].join(geo['TBM10'],how='inner',lsuffix='_9',rsuffix='_10')
    pair['separation']=np.sqrt(sum((pair[c+'_9']-pair[c+'_10'])**2 for c in ['x','y','z']))
    pair.to_csv(DEST/'cross_tunnel_geometry_20m.csv',encoding='utf-8-sig')
    geostat=dict(common_bins_all_position_rows=len(pair),separation_quantiles=pair.separation.quantile([0,.1,.5,.9,1]).to_dict(),
                 bins_over_100m=int(pair.separation.gt(100).sum()))
    print('GEOMETRY',json.dumps(geostat),flush=True)
    rows=[]
    for width in [5,20,50]:
        cells={m:episodes(d,width).set_index('bin_id') for m,d in data.items()}
        for m,z in cells.items(): z.to_csv(DEST/f'{m}_cell_episodes_{width}m.csv',encoding='utf-8-sig')
        for fraction in [.5,.8]:
            for target,source in [('TBM9','TBM10'),('TBM10','TBM9')]:
                q=availability(cells[target],cells[source],fraction)
                q.to_csv(DEST/f'{target}_from_{source}_{width}m_cover{fraction}.csv',encoding='utf-8-sig')
                ready=q.source_archive_ready
                eligible=ready&q.target_label_eligible
                counts=q.loc[eligible,'mature_support_count']
                rows.append(dict(target=target,source=source,bin_width_m=width,min_active_position_fraction=fraction,
                                 target_query_cells=len(q),source_ready_at_query=int(ready.sum()),
                                 both_eligible_and_source_ready=int(eligible.sum()),
                                 eligible_with_at_least_5_support=int((counts>=5).sum()),
                                 eligible_with_at_least_20_support=int((counts>=20).sum()),
                                 support_count_median=counts.median(),support_count_max=counts.max()))
    result=pd.DataFrame(rows)
    result.to_csv(DEST/'availability_summary.csv',index=False,encoding='utf-8-sig')
    (DEST/'geometry_summary.json').write_text(json.dumps(geostat,indent=2),encoding='utf-8')
    config=dict(bin_widths=[5,20,50],min_active_position_fractions=[.5,.8],bounded_crossing='same file; dt>0 and <=60s; step>0 and <=2m; previous observation inside cell',
                scope='Candidate feasibility only, F/T/v positive, no final n or full signal qualification',
                limitations=['XYZ geometry uses retrospective cell medians, diagnostic only',
                             'Online episode closure uses first observed crossing, never later revisits',
                             'Coverage QC uses the completed label; queries are counted separately from eligible outcomes',
                             'Observed integer-position fraction is not independent proof of physical coverage',
                             'Median F/T here is not a final label specification: stored time-row mean is diagnostic',
                             'Timestamp instant availability assumed; no communication delay measurements',
                             'Remaining position/coordinate anomalies have not been automatically repaired',
                             'Support cell counts are correlated, not independent training examples'])
    # Correct description: episode table stores an arithmetic row mean.
    config['limitations'][4]='Stored F/T arithmetic time-row mean is diagnostic, not the final equal-space label'
    (DEST/'availability_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(result.to_string(index=False),flush=True)


if __name__=='__main__': main()
