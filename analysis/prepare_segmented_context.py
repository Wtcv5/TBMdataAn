"""Preserve causal observations and explicit breaks without interpolation."""
import hashlib
import json
import numpy as np
import pandas as pd
from audit_spatial_task import load_target, OUT

DEST=OUT/'segmented_context_v1'


def main():
    DEST.mkdir(exist_ok=True);d,paths=load_target()
    paths += [OUT/'paired_memory_v0/config.json',OUT/'paired_memory_v0/development_dataset.npz',OUT/'mechanism_probes_v1/query_manifest.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    cfg=json.loads(paths[-3].read_text(encoding='utf-8'));mean=np.array(cfg['input_mean']);std=np.array(cfg['input_std'])
    mf=pd.read_csv(paths[-1],parse_dates=['query_time'])
    times=d.time.to_numpy(dtype='datetime64[ns]');segments=[];observations=[];by_query=[]
    for i,r in mf.iterrows():
        q=np.datetime64(r.query_time);lo=np.searchsorted(times,q-np.timedelta64(1800,'s'),'left');hi=np.searchsorted(times,q,'right')
        ix=np.arange(lo,hi);ix=ix[d.valid.iloc[ix].to_numpy()]
        groups=[];current=[];reason='window_start'
        for index in ix:
            why=[]
            if current:
                previous=current[-1];dt=float((times[index]-times[previous])/np.timedelta64(1,'s'))
                if index!=previous+1:why.append('invalid_or_conflict_record')
                if d.source_id.iloc[index]!=d.source_id.iloc[previous]:why.append('file_boundary')
                if dt>60:why.append('logging_gap')
                if dt<=0:why.append('nonincreasing_time')
            if why:
                groups.append((current,reason));current=[];reason=';'.join(why)
            current.append(int(index))
        if current:groups.append((current,reason))
        assert groups and times[groups[-1][0][-1]]==q
        query=[]
        for j,(indices,why) in enumerate(groups):
            g=d.iloc[indices];x=np.zeros((len(g),6),dtype=np.float32)
            x[:,:4]=(np.log1p(g[['F','T','n','v']].to_numpy())-mean)/std
            x[:,4]=(times[indices]-q)/np.timedelta64(1,'s')/300;x[:,5]=1
            assert np.all(x[:,4]<=0)
            query.append(x)
            segments.append(dict(query_index=i,segment=j,length=len(g),start=str(g.time.iloc[0]),end=str(g.time.iloc[-1]),break_before=why,source_id=int(g.source_id.iloc[0])))
            for k,index in enumerate(indices):observations.append(dict(query_index=i,segment=j,point=k,source_id=int(d.source_id.iloc[index]),source_row=int(d.row.iloc[index]),time=str(times[index]),relative_time=float(x[k,4])))
        by_query.append(query)
    maxsegments=max(map(len,by_query));maxpoints=max(len(x) for q in by_query for x in q)
    x=np.zeros((len(mf),maxsegments,maxpoints,6),dtype=np.float32);lengths=np.zeros((len(mf),maxsegments),dtype=np.int64)
    for i,query in enumerate(by_query):
        for j,seg in enumerate(query):x[i,j,:len(seg)]=seg;lengths[i,j]=len(seg)
    np.savez_compressed(DEST/'context_dataset.npz',segments=x,lengths=lengths)
    pd.DataFrame(segments).to_csv(DEST/'segments.csv',index=False);pd.DataFrame(observations).to_csv(DEST/'observation_lineage.csv',index=False)
    mf['context_segments']=[len(q) for q in by_query];mf['context_points']=[sum(map(len,q)) for q in by_query]
    mf.to_csv(DEST/'query_manifest.csv',index=False)
    summary=mf[mf.probe_included].groupby('split').agg(queries=('bin_id','size'),median_segments=('context_segments','median'),max_segments=('context_segments','max'),median_points=('context_points','median'),minimum_points=('context_points','min'))
    summary.to_csv(DEST/'coverage_summary.csv')
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    config=dict(input_hashes=hashes,history_seconds=1800,max_segments=maxsegments,max_points_per_segment=maxpoints,
                all_observations_preserved=True,interpolation=False,state_carry_between_segments=False,
                split_counts=mf[mf.probe_included].split.value_counts().to_dict(),
                policy='Same original153 eligible queries. Finite nonnegative nonconflicting observations only. Split on invalid intervening record, file boundary, dt>60 or dt<=0. Zero-valued valid observations retained. Each segment encoded independently.',
                caveat='Restores observation coverage, not independent sample count or label quality; no new test split')
    (DEST/'data_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(summary.to_string());print('shape',x.shape,flush=True)


if __name__=='__main__':main()
