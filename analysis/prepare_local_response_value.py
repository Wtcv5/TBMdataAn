"""Outcome-blind operating-matched section controls for a local information audit."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'outputs';BASE=OUT/'twin_operator_transport_v1';DEST=OUT/'local_response_value_v1'


def operating_features(x):
    span=x[:,-1,6]-x[:,0,6]
    return np.c_[x[:,-1,:6],(x[:,-1,:6]-x[:,0,:6])/np.maximum(span[:,None],1e-6),np.diff(x[:,:,6],axis=1)]


def main():
    DEST.mkdir(exist_ok=True);a=dict(np.load(BASE/'dataset.npz'));b=np.load(OUT/'minimal_twin_dynamics_v1/source_dataset.npz')
    mf=pd.read_csv(BASE/'query_manifest.csv');original=pd.read_csv(OUT/'response_transfer_v1/manifest.csv')
    source_path=OUT/'response_knowledge_v1/TBM10_commands.parquet';source=pd.read_parquet(source_path,columns=['position_candidate'])
    fit=operating_features(b['source_train_x']);scale=np.maximum(fit.std(0),.05)
    indices=original[original.group.eq('source_train')].sort_values('array_row').query_row.to_numpy();bins_fit=np.floor(source.position_candidate.to_numpy()[indices]/5)
    spans_fit=np.round(-b['source_train_x'][:,0,6]*60).astype(int);distances=[];anchor_records=[]
    for i in np.linspace(0,len(fit)-1,800).astype(int):
        candidates=np.flatnonzero((bins_fit!=bins_fit[i])&(spans_fit==spans_fit[i]))
        if not len(candidates):continue
        distance=np.sqrt(np.mean(((fit[candidates]-fit[i])/scale)**2,1));pick=int(candidates[np.argmin(distance)]);d=float(distance.min())
        distances.append(d);anchor_records.append(dict(anchor=int(i),donor=pick,distance=d))
    caliper=float(np.quantile(distances,.95))
    pool_x=a['archive_x'][a['archive_valid']];pool_response=a['archive_y'][a['archive_valid']]
    pool_bin=a['archive_bin'][a['archive_valid']];mature=a['archive_maturity'][a['archive_valid']]
    pool_archive=np.broadcast_to(np.arange(len(a['archive_x']))[:,None],a['archive_valid'].shape)[a['archive_valid']]
    pool_horizon=a['archive_horizon'][a['archive_valid']];pf=operating_features(pool_x);spans=np.round(-pool_x[:,0,6]*60).astype(int)
    qf=operating_features(a['query_x']);qs=np.round(-a['query_x'][:,0,6]*60).astype(int)
    correct=np.full((len(qf),4),-1,int);wrong=correct.copy();global_match=correct.copy();mask=np.zeros_like(correct,bool);records=[]
    for i in range(len(qf)):
        same=np.flatnonzero((pool_bin==a['query_bin'][i])&(mature<a['query_start'][i])&(spans==qs[i]))
        status='no_span_match';cd=[];wd=[];ad=[];section_gap=[]
        if len(same):
            distance=np.sqrt(np.mean(((pf[same]-qf[i])/scale)**2,1));cx=same[np.argsort(distance,kind='stable')[:4]]
            allowed=np.flatnonzero((pool_bin!=a['query_bin'][i])&(mature<a['query_start'][i])&(spans==qs[i]));picked=[]
            for anchor in cx:
                if not len(allowed):break
                dist=np.sqrt(np.mean(((pf[allowed]-pf[anchor])/scale)**2,1));order=np.argsort(dist,kind='stable')
                donor=next((int(allowed[k]) for k in order if int(allowed[k]) not in picked),None)
                if donor is not None:picked.append(donor)
            if len(picked)==len(cx):
                n=len(cx);cd=np.sqrt(np.mean(((pf[cx]-qf[i])/scale)**2,1));wd=np.sqrt(np.mean(((pf[picked]-qf[i])/scale)**2,1));ad=np.sqrt(np.mean(((pf[cx]-pf[picked])/scale)**2,1))
                section_gap=np.abs(pool_bin[picked]-a['query_bin'][i])*5
                correct[i,:n]=cx;wrong[i,:n]=picked;mask[i,:n]=True
                global_allowed=np.flatnonzero((mature<a['query_start'][i])&(spans==qs[i]));gd=np.sqrt(np.mean(((pf[global_allowed]-qf[i])/scale)**2,1));global_match[i,:n]=global_allowed[np.argsort(gd,kind='stable')[:n]]
                status='strict_overlap' if max(cd.max(),wd.max(),ad.max())<=caliper else 'weak_overlap'
            else:status='no_budget_matched_wrong'
        records.append(dict(array_row=i,group=mf.group.iloc[i],candidate_bin=int(a['query_bin'][i]),status=status,pairs=int(mask[i].sum()),
            correct_to_query_mean=float(np.mean(cd)) if len(cd) else None,wrong_to_query_mean=float(np.mean(wd)) if len(wd) else None,
            source_pair_match_max=float(np.max(ad)) if len(ad) else None,minimum_wrong_section_distance_m=float(np.min(section_gap)) if len(section_gap) else None))
    # Source-response permutation preserves candidate section and both observed
    # span and mature response horizon. No target outcomes enter permutation.
    rng=np.random.default_rng(20261102);permutation=np.arange(len(pool_x))
    grouping=pd.DataFrame(dict(bin=pool_bin,span=spans,horizon=np.round(pool_horizon,5)))
    for _,g in grouping.groupby(['bin','span','horizon']):
        ix=g.index.to_numpy();permutation[ix]=rng.permutation(ix)
    manifest=pd.DataFrame(records);manifest.to_csv(DEST/'matching_manifest.csv',index=False)
    manifest.groupby(['group','status']).size().rename('queries').to_csv(DEST/'coverage.csv')
    pd.DataFrame(anchor_records).to_csv(DEST/'caliper_training_anchors.csv',index=False)
    np.savez_compressed(DEST/'matching.npz',pool_x=pool_x,pool_response=pool_response,pool_bin=pool_bin,pool_maturity=mature,pool_horizon=pool_horizon,pool_archive=pool_archive,
        query_operating=qf,pool_operating=pf,matching_scale=scale,correct=correct,wrong=wrong,global_match=global_match,mask=mask,permutation=permutation)
    paths=[BASE/'dataset.npz',BASE/'data_config.json',BASE/'query_manifest.csv',OUT/'minimal_twin_dynamics_v1/source_dataset.npz',OUT/'response_transfer_v1/manifest.csv',source_path]
    protocol=dict(input_hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        primary='Additional local dynamic response value on strictly operating-overlapping queries; current section vs operating-matched wrong section and global matched archive',
        matching='Exact observed history span;15current/history-rate/timing features; RMS distance scaled by source-training input std (floor.05); up to4correct nearest rows; wrong rows nearest to each correct anchor without replacement',
        caliper=caliper,caliper_rule='95th percentile cross-section same-span nearest distances of800fixed source training input anchors, no target outcomes',
        strict_rule='Every correct/query,wrong/query,correct/wrong distance <=training caliper; all archives mature before target history; same response-pair budgets',
        spatial_caveat='Wrong controls differ by at least one candidate5m section, not necessarily independent geology. Correspondence is candidate, not certified common chainage. Operating fields/units are not fully certified.',
        conditioner='Reuse5fixed GRU source pretraining checkpoints. They used100target training labels for normalization; this audit is NOT a10or23total-label method.',
        inference='No new neural architecture/training; ridge probes are information diagnostics, not proposed engineering model or algorithm novelty',
        source_permutation_changed_fraction=float(np.mean(permutation!=np.arange(len(permutation)))))
    (DEST/'matching_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(manifest.groupby(['group','status']).size().to_string());print('caliper',caliper,'pool',len(pool_x),'source permutation changed',protocol['source_permutation_changed_fraction'],flush=True)


if __name__=='__main__':main()
