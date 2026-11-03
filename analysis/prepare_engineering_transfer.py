"""Remove unused memory/source-history eligibility, retain causal task rules."""
import hashlib
import json
import numpy as np
import pandas as pd
from train_paired_memory import load_machine, OUT

DEST=OUT/'engineering_transfer_v1'


def main():
    DEST.mkdir(exist_ok=True)
    paths=[OUT/'paired_memory_v0/config.json',OUT/'paired_memory_v0/development_dataset.npz',OUT/'paired_memory_v0/query_manifest.csv']
    paths+=sorted((OUT/'canonical').glob('TBM9-*.parquet'))+sorted((OUT/'canonical').glob('TBM10-*.parquet'))
    paths+=[OUT/'g0_layout_probe'/f'{m}_position_candidates.parquet' for m in ['TBM9','TBM10']]
    paths+=[OUT/'g0_geometry_availability'/f'{m}_cell_episodes_5m.csv' for m in ['TBM9','TBM10']]
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    cfg=json.loads(paths[0].read_text(encoding='utf-8'));old=pd.read_csv(paths[2]);oldarray=np.load(paths[1]);oldbins=set(old.bin_id)
    source,sa=load_machine('TBM10',require_history=False);target,ta=load_machine('TBM9')
    vs=pd.Timestamp(cfg['validation_start']);es=pd.Timestamp(cfg['evaluation_start'])
    arrays={k:[] for k in ['history','source','y','persistence']};manifest=[];qualification=[]
    for key,t in sorted(target.items(),key=lambda item:item[1]['query']):
        status='included';s=source.get(key)
        if s is None:status='no_qualified_source_archive'
        elif s['completion']>t['query']:status='source_not_mature_at_query'
        if t['query']<vs and t['completion']<vs:split='train'
        elif vs<=t['query']<es and t['completion']<es:split='validation'
        elif t['query']>=es:split='evaluation'
        else:split='purged';status='label_crosses_split_boundary'
        qualification.append(dict(bin_id=key,query_time=t['query'],label_maturity=t['completion'],split=split,status=status))
        if status!='included':continue
        for k,value in [('history',t['history']),('source',s['token']),('y',np.log1p(t['label'])),('persistence',t['last'])]:arrays[k].append(value)
        manifest.append(dict(bin_id=key,query_time=t['query'],label_maturity=t['completion'],source_maturity=s['completion'],
                             split=split,previously_evaluated_bin=key in oldbins,
                             source_age_days=(t['query']-s['completion']).total_seconds()/86400,
                             source_files=';'.join(map(str,s['source_ids'])),target_files=';'.join(map(str,t['source_ids']))))
    a={k:np.asarray(v) for k,v in arrays.items()};mf=pd.DataFrame(manifest)
    mean=np.array(cfg['input_mean']);std=np.array(cfg['input_std']);ym=np.array(cfg['label_log_mean']);ys=np.array(cfg['label_log_std'])
    for k in ['history','source']:
        valid=a[k][...,-1]>0;a[k][...,:4]=np.where(valid[...,None],(a[k][...,:4]-mean)/std,0)
    a['y']=(a['y']-ym)/ys
    matches=0
    for i,r in mf.iterrows():
        previous=old.index[old.bin_id.eq(r.bin_id)].to_numpy()
        if not len(previous):continue
        j=previous[0];assert old.split.iloc[j]==r.split
        for k in a:assert np.allclose(a[k][i],oldarray[k][j],atol=2e-6),f'Changed common query {r.bin_id}/{k}'
        matches+=1
    assert matches==len(old)==156
    mf.to_csv(DEST/'query_manifest.csv',index=False);pd.DataFrame(qualification).to_csv(DEST/'qualification.csv',index=False)
    np.savez_compressed(DEST/'dataset.npz',**a)
    counts=mf.groupby(['split','previously_evaluated_bin']).size().unstack(fill_value=0);counts.to_csv(DEST/'coverage_summary.csv')
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    result=dict(input_hashes=hashes,source=sa,target=ta,split_counts=mf.split.value_counts().to_dict(),old_queries_unchanged=matches,
                validation_start=str(vs),evaluation_start=str(es),input_mean=mean.tolist(),input_std=std.tolist(),label_log_mean=ym.tolist(),label_log_std=ys.tolist(),
                task='At target running cell entry, forecast first-passage candidate5m equal-position running mean F/T with target5min history and already matured source archive',
                intended_use='Exploratory section-level load trend reference; not instantaneous peak, alarm threshold or optimal control',
                removed_requirements=['At least4 matured paired support labels','Source archive must have its own valid short history','A causal wrong-source donor must exist'],
                retained_requirements=['Target valid causal5min history >=4 observations, same file, no invalid bridging or gap>60s','Source and target cell >=4 of5 positive valid observed positions and bounded closure','Source archive completed before target query','Original fixed split boundaries and label purge'],
                scaling='Reuse original training-only scalers for stable common-query comparison; no heldout statistics',
                primary_target='T',primary_metric='MAE',primary_reference='self_attention',
                contribution_policy='Document meaningful, repeatable improvement in the specified main engineering task; no requirement to win all targets or all conditions',
                limitations=['Expanded developmental replay; new bins are not independent external validation','Candidate position/units remain uncertified','Future label availability filters evaluation eligibility only, not deployable admission rules'])
    (DEST/'data_config.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('COUNTS',result['split_counts'],'UNCHANGED',matches);print(counts.to_string());print(pd.DataFrame(qualification).status.value_counts().to_string(),flush=True)


if __name__=='__main__':main()
