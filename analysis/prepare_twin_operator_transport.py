"""Pack causal candidate-section archives and exactly23 target training labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

OUT=Path(__file__).resolve().parent/'outputs';DEST=OUT/'twin_operator_transport_v1'
BASE=OUT/'response_transfer_v1';LINK=OUT/'twin_response_chain_v1'
ARCHIVE_PAIRS=16


def seconds(series):return series.to_numpy(dtype='datetime64[ns]').astype(np.int64)/1e9


def batch(a,indices):
    """Model inputs contain nominal horizon only; query truth is returned separately."""
    ids=np.asarray(indices);b=len(ids);calids=np.tile(a['calibration_archive_index'],(b,1))
    def bank(archive_ids):
        return dict(history=torch.tensor(a['archive_x'][archive_ids]),response=torch.tensor(a['archive_y'][archive_ids]),
            horizon_minutes=torch.tensor(a['archive_horizon'][archive_ids]),valid=torch.tensor(a['archive_valid'][archive_ids]),
            maturity=torch.tensor(a['archive_maturity'][archive_ids]),bin=torch.tensor(a['archive_bin'][archive_ids]),role='source',machine='TBM10')
    def repeated(key):return torch.tensor(np.broadcast_to(a[key],(b,)+a[key].shape).copy())
    pairs=dict(history=repeated('calibration_x'),response=repeated('calibration_y'),horizon_minutes=repeated('calibration_horizon'),
               valid=torch.tensor(a['calibration_valid'][ids]),maturity=repeated('calibration_maturity'),start=repeated('calibration_start'),
               bin=repeated('calibration_bin'),source=bank(calids),machine='TBM9')
    kwargs=dict(history=torch.tensor(a['query_x'][ids]),source_bank=bank(a['query_archive_index'][ids]),calibration_pairs=pairs,
        history_start=torch.tensor(a['query_start'][ids]),query_bin=torch.tensor(a['query_bin'][ids]),nominal_horizon_seconds=torch.full((b,),20.))
    return kwargs,torch.tensor(a['query_y'][ids])


def main():
    DEST.mkdir(exist_ok=True)
    paths=[BASE/'dataset.npz',BASE/'manifest.csv',BASE/'data_config.json',LINK/'target_source_link_manifest.csv',LINK/'source_response_pair_manifest.csv',OUT/'response_knowledge_v1/TBM10_commands.parquet',OUT/'response_knowledge_v1/TBM9_commands.parquet']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    raw=np.load(BASE/'dataset.npz');mf=pd.read_csv(BASE/'manifest.csv',parse_dates=['history_start','query_time','label_time'])
    link=pd.read_csv(LINK/'target_source_link_manifest.csv');good=link[link.status.eq('causal_candidate_source_available')]
    pairs=pd.read_csv(LINK/'source_response_pair_manifest.csv',parse_dates=['history_start','label_time','archive_maturity'])
    fields=['F','T','n','v','n_set','v_set'];source=pd.read_parquet(paths[-2]);target_cache=pd.read_parquet(paths[-1])
    values=source[fields].to_numpy(float);target_values=target_cache[fields].to_numpy(float)
    times=source.time.to_numpy(dtype='datetime64[ns]');target_times=target_cache.time.to_numpy(dtype='datetime64[ns]')
    target=mf[mf.machine.eq('TBM9')].set_index(['group','array_row'])
    # Recompute scales from23labels; the old100-label scaler violates that budget.
    training=[target.loc[(r.group,r.array_row)] for r in good[good.group.eq('target_train')].itertuples()]
    train_logs=np.stack([np.log1p(target_values[r.query_row-3:r.query_row+1]) for r in training])
    train_delta=np.array([np.log1p(target_cache['T'].iloc[r.label_row])-np.log1p(target_cache['T'].iloc[r.query_row]) for r in training])
    mean=train_logs.reshape(-1,6).mean(0);std=np.maximum(train_logs.reshape(-1,6).std(0),.05)
    cfg=dict(feature_order=fields+['relative_time_minutes'],input_mean=mean.tolist(),input_std=std.tolist(),
        label_delta_mean=float(train_delta.mean()),label_delta_std=max(float(train_delta.std()),.05),target_label_budget=23,
        scaling='Only23paired target training windows; no old100-label scaler reused')
    (DEST/'data_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    archive=[];arrays={k:[] for k in ['archive_x','archive_y','archive_horizon','archive_valid','archive_maturity','archive_bin']};lookup={}
    lineage=[]
    for key,g in pairs.groupby('bin_id',sort=True):
        # Chronological nonoverlapping response intervals, followed by fixed
        # evenly spaced selection. Neither target outcomes nor source outcomes rank them.
        selected=[];last=pd.Timestamp('1900-01-01')
        for row in g.sort_values('history_start').itertuples():
            if row.history_start>last:selected.append(row);last=row.label_time
        picks=np.unique(np.linspace(0,len(selected)-1,min(ARCHIVE_PAIRS,len(selected))).round().astype(int))
        xx=np.zeros((ARCHIVE_PAIRS,4,7),np.float32);yy=np.zeros(ARCHIVE_PAIRS,np.float32);hh=np.ones(ARCHIVE_PAIRS,np.float32)
        valid=np.zeros(ARCHIVE_PAIRS,bool);maturity=np.zeros(ARCHIVE_PAIRS,np.float64);bins=np.full(ARCHIVE_PAIRS,int(key),np.int64)
        for j,pick in enumerate(picks):
            r=selected[pick];i=r.query_row;l=r.label_row;hist=np.arange(i-3,i+1)
            xx[j,:,:6]=(np.log1p(values[hist])-np.array(cfg['input_mean']))/np.array(cfg['input_std'])
            xx[j,:,6]=(times[hist]-times[i])/np.timedelta64(1,'s')/60
            yy[j]=(np.log1p(source['T'].iloc[l])-np.log1p(source['T'].iloc[i])-cfg['label_delta_mean'])/cfg['label_delta_std']
            hh[j]=(times[l]-times[i])/np.timedelta64(1,'s')/60;valid[j]=True;maturity[j]=r.archive_maturity.value/1e9
            lineage.append(dict(archive_index=len(archive),slot=j,bin_id=int(key),query_row=i,label_row=l,history_start=r.history_start,label_time=r.label_time,archive_maturity=r.archive_maturity))
        lookup[int(key)]=len(archive);archive.append(key)
        for name,value in zip(arrays,[xx,yy,hh,valid,maturity,bins]):arrays[name].append(value)
    a={k:np.asarray(v) for k,v in arrays.items()};records=[];qx=[];qy=[];truth=[];current=[]
    for r in good.itertuples():
        old=target.loc[(r.group,r.array_row)];i=int(old.query_row);l=int(old.label_row)
        x=np.zeros((4,7),np.float32);x[:,:6]=(np.log1p(target_values[i-3:i+1])-mean)/std
        x[:,6]=(target_times[i-3:i+1]-target_times[i])/np.timedelta64(1,'s')/60;qx.append(x)
        qy.append((np.log1p(target_cache['T'].iloc[l])-np.log1p(target_cache['T'].iloc[i])-cfg['label_delta_mean'])/cfg['label_delta_std'])
        truth.append(raw[r.group+'_truth'][r.array_row]);current.append(raw[r.group+'_current_log_T'][r.array_row])
        records.append(dict(group=r.group,array_row=len(records),original_array_row=r.array_row,candidate_bin=int(r.candidate_bin),
            archive_index=lookup[int(r.candidate_bin)],query_time=old.query_time,history_start=old.history_start,label_time=old.label_time,
            actual_horizon_seconds=old.actual_horizon_seconds))
    qm=pd.DataFrame(records);a.update(query_x=np.asarray(qx),query_y=np.asarray(qy,dtype=np.float32),query_truth=np.asarray(truth),query_current_log_T=np.asarray(current),
        query_start=seconds(qm.history_start),query_bin=qm.candidate_bin.to_numpy(np.int64),query_archive_index=qm.archive_index.to_numpy(np.int64))
    train=qm.group.eq('target_train').to_numpy();cal=qm[train]
    a.update(calibration_x=a['query_x'][train],calibration_y=a['query_y'][train],calibration_horizon=cal.actual_horizon_seconds.to_numpy(np.float32)/60,
        calibration_maturity=seconds(cal.label_time),calibration_start=seconds(cal.history_start),calibration_bin=cal.candidate_bin.to_numpy(np.int64),
        calibration_archive_index=cal.archive_index.to_numpy(np.int64))
    a['calibration_valid']=a['calibration_maturity'][None,:]<a['query_start'][:,None]
    assert len(a['calibration_y'])==23 and qm.group.value_counts().to_dict()=={'target_evaluation':668,'target_validation':90,'target_train':23}
    for i in range(len(qm)):
        j=a['query_archive_index'][i];assert (a['archive_maturity'][j][a['archive_valid'][j]]<a['query_start'][i]).all()
    for j,idx in enumerate(a['calibration_archive_index']):assert (a['archive_maturity'][idx][a['archive_valid'][idx]]<a['calibration_start'][j]).all()
    np.savez_compressed(DEST/'dataset.npz',**a);qm.to_csv(DEST/'query_manifest.csv',index=False);pd.DataFrame(lineage).to_csv(DEST/'archive_lineage.csv',index=False)
    for path,digest in hashes.items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    result=dict(status='prepared',input_hashes=hashes,query_counts=qm.group.value_counts().to_dict(),target_training_labels=23,
        target_validation_labels=90,archive_pairs_per_section_maximum=ARCHIVE_PAIRS,source_sections=len(archive),
        source_training_stage='Not prepared here. Never use a source query own future completed section as pretraining context; only earlier mature source responses are admissible.',
        note='All23training labels may act as mature calibration contexts; zero/partial contexts at early training queries are masked. Existing explored development cohort, candidate spatial correspondence only.',
        primary_query_horizon_seconds=20,actual_query_label_delay_not_an_input=True,new_training_fits=0)
    (DEST/'data_protocol.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='input_hashes'}))


if __name__=='__main__':main()
