"""Shared source data and causal operating-response moments for the small model."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from audit_minimal_identification import DEST, BASE, OUT
from minimal_twin_dynamics import archive_features


def main():
    DEST.mkdir(exist_ok=True);cfg=json.loads((BASE/'data_config.json').read_text());target=dict(np.load(BASE/'dataset.npz'))
    mf=pd.read_csv(OUT/'response_transfer_v1/manifest.csv',parse_dates=['history_start','query_time','label_time'])
    path=OUT/'response_knowledge_v1/TBM10_commands.parquet';s=pd.read_parquet(path);values=s[['F','T','n','v','n_set','v_set']].to_numpy(float);times=s.time.to_numpy(dtype='datetime64[ns]')
    arrays={};groups={};lineage=[]
    for group in ['source_train','source_validation']:
        g=mf[mf.group.eq(group)].sort_values('array_row');xx=[];yy=[];current=[];truth=[];bins=[]
        for r in g.itertuples():
            hist=np.arange(r.query_row-3,r.query_row+1);x=np.zeros((4,7),np.float32)
            x[:,:6]=(np.log1p(values[hist])-np.array(cfg['input_mean']))/np.array(cfg['input_std']);x[:,6]=(times[hist]-times[r.query_row])/np.timedelta64(1,'s')/60
            xx.append(x);yy.append(np.log1p(s['T'].iloc[r.label_row])-np.log1p(s['T'].iloc[r.query_row]));current.append(np.log1p(s['T'].iloc[r.query_row]));truth.append(s['T'].iloc[r.label_row])
            pos=float(s.position_candidate.iloc[r.query_row]);bins.append(int(np.floor(pos/5)) if np.isfinite(pos) else -1)
        arrays[group+'_x']=np.asarray(xx);arrays[group+'_delta']=np.asarray(yy,np.float32);arrays[group+'_current']=np.asarray(current);arrays[group+'_truth']=np.asarray(truth);groups[group]=(g,np.asarray(bins))
    # Pretraining query contexts use ONLY earlier mature source TRAIN responses.
    # Prefer same candidate section if already observed, otherwise recent global
    # source training responses. Completed own future section is never accessed.
    train,bins=groups['source_train'];ends=train.label_time.to_numpy();features=[]
    for group,(g,query_bins) in groups.items():
        ff=[]
        for i,r in enumerate(g.itertuples()):
            eligible=np.flatnonzero(ends<np.datetime64(r.history_start));local=eligible[bins[eligible]==query_bins[i]]
            donors=(local if len(local) else eligible)[-16:]
            if not len(donors):ff.append(np.zeros(10,np.float32));continue
            x=arrays['source_train_x'][donors];delta=arrays['source_train_delta'][donors]
            horizon=train.iloc[donors].actual_horizon_seconds.to_numpy(np.float32)/60;rate=delta/horizon
            ff.append(np.r_[x[:,-1,:6].mean(0),rate.mean(),rate.std(),horizon.mean(),1].astype(np.float32))
            for j in donors:lineage.append(dict(group=group,array_row=i,donor_array_row=int(j),donor_label_time=train.iloc[j].label_time,query_history_start=r.history_start,local_section=bool(len(local))))
        arrays[group+'_features']=np.asarray(ff)
    raw_delta=target['archive_y']*cfg['label_delta_std']+cfg['label_delta_mean']
    af=archive_features(torch.tensor(target['archive_x']),torch.tensor(raw_delta),torch.tensor(target['archive_horizon']),torch.tensor(target['archive_valid'])).numpy()
    arrays['target_features']=af[target['query_archive_index']]
    # Fixed causal wrong-section donor with at least the same number of pairs.
    qmf=pd.read_csv(BASE/'query_manifest.csv');wrong=[];donor_records=[]
    for i,row in qmf.iterrows():
        current=int(target['query_archive_index'][i]);count=int(target['archive_valid'][current].sum());mature=target['archive_maturity'].max(1)
        candidates=np.flatnonzero((mature<target['query_start'][i])&(target['archive_valid'].sum(1)>=count)&(np.arange(len(af))!=current))
        if not len(candidates):raise RuntimeError('No budget-matched causal wrong archive')
        # Deterministic position-only negative control, never outcome-selected.
        j=int(candidates[np.argmax(np.abs(target['archive_bin'][candidates,0]-row.candidate_bin))]);valid=target['archive_valid'][j].copy();valid[np.flatnonzero(valid)[count:]]=False
        feat=archive_features(torch.tensor(target['archive_x'][j:j+1]),torch.tensor(raw_delta[j:j+1]),torch.tensor(target['archive_horizon'][j:j+1]),torch.tensor(valid[None])).numpy()[0]
        wrong.append(feat);donor_records.append(dict(array_row=i,target_bin=int(row.candidate_bin),source_archive=current,wrong_archive=j,wrong_bin=int(target['archive_bin'][j,0]),pairs=count))
    arrays['target_wrong_features']=np.asarray(wrong)
    np.savez_compressed(DEST/'source_dataset.npz',**arrays);pd.DataFrame(lineage).to_csv(DEST/'source_context_lineage.csv',index=False);pd.DataFrame(donor_records).to_csv(DEST/'wrong_archive_manifest.csv',index=False)
    paths=[path,BASE/'dataset.npz',BASE/'data_config.json',BASE/'query_manifest.csv',OUT/'response_transfer_v1/manifest.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (DEST/'preparation.json').write_text(json.dumps(dict(input_hashes=hashes,source_train=5000,source_validation=800,target_training=23,
        source_context='Earlier mature source training only; same section when available, otherwise recent global; at most16',
        target_context='Completed corresponding candidate source section; fixed archive moments; no target contextual labels added to inputs',
        wrong_archive='Position-only fixed wrong section, mature before target history and same response-pair count'),indent=2),encoding='utf-8')
    print('Prepared',len(lineage),'causal source context links;',len(wrong),'budget-matched wrong-section features')


if __name__=='__main__':main()
