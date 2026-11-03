"""Outcome-free 3D consistency diagnostics, not a certified chainage alignment."""
import json
import numpy as np
import pandas as pd
from prepare_local_response_value import DEST,BASE,OUT


def main():
    a=np.load(BASE/'dataset.npz');mf=pd.read_csv(BASE/'query_manifest.csv');original=pd.read_csv(OUT/'response_transfer_v1/manifest.csv').set_index(['group','array_row'])
    source=pd.read_parquet(OUT/'response_knowledge_v1/TBM10_commands.parquet',columns=['source_id','row']);target=pd.read_parquet(OUT/'response_knowledge_v1/TBM9_commands.parquet',columns=['source_id','row'])
    geometry={}
    for machine,cache in [('TBM10',source),('TBM9',target)]:
        g=pd.read_parquet(OUT/'g0_layout_probe'/f'{machine}_position_candidates.parquet',columns=['source_id','row','x_candidate','y_candidate','z_candidate'])
        geometry[machine]=cache.merge(g,on=['source_id','row'],how='left',validate='one_to_one')[['x_candidate','y_candidate','z_candidate']].to_numpy(float)
    lineage=pd.read_csv(BASE/'archive_lineage.csv');centers=np.full((len(a['archive_x']),3),np.nan)
    for idx,g in lineage.groupby('archive_index'):
        points=geometry['TBM10'][g.query_row.to_numpy()];centers[idx]=np.nanmedian(points,axis=0)
    rows=[];maturity=a['archive_maturity'].max(1);bins=a['archive_bin'][:,0]
    for r in mf.itertuples():
        old=original.loc[(r.group,r.original_array_row)];point=geometry['TBM9'][int(old.query_row)]
        if not np.isfinite(point).all():continue
        i=int(r.array_row);idx=int(a['query_archive_index'][i]);eligible=np.flatnonzero((maturity<a['query_start'][i])&np.isfinite(centers).all(1))
        distance=np.sqrt(((centers[eligible]-point)**2).sum(1));nearest=int(eligible[np.argmin(distance)])
        rows.append(dict(array_row=i,group=r.group,candidate_bin=r.candidate_bin,same_candidate_distance_3d=float(np.sqrt(((centers[idx]-point)**2).sum())),
            nearest_mature_source_distance_3d=float(distance.min()),nearest_source_bin=int(bins[nearest]),nearest_bin_offset_m=float((bins[nearest]-r.candidate_bin)*5)))
    data=pd.DataFrame(rows);data.to_csv(DEST/'geometry_diagnostics.csv',index=False)
    report=dict(rows=len(data),same_candidate_distance_median=float(data.same_candidate_distance_3d.median()),
        same_candidate_distance_q95=float(data.same_candidate_distance_3d.quantile(.95)),nearest_bin_offset_median=float(data.nearest_bin_offset_m.median()),
        caveat='Uses restored candidate XYZ and median source archive coordinates; no certified reference frame, survey accuracy or common-geology identity. Nearest-XYZ bin not adopted as a corrected correspondence; no outcomes used.')
    (DEST/'geometry_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))


if __name__=='__main__':main()
