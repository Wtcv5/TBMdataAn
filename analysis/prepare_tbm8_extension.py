"""Freeze source-before-target TBM8 extension data; no training or scoring."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_response_transfer import balanced

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/outputs';CAP=OUT/'data_capacity_v1'
DEST=OUT/'tbm8_extension_v1';DIRECTIONS=['TBM10_to_TBM8','TBM9_to_TBM8'];BUDGETS=[100,500,1000]
GROUPS=['source_train','source_validation','target_train_100','target_train_500','target_train_1000','target_validation','target_evaluation']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    DEST.mkdir(exist_ok=True)
    if (DEST/'preparation.json').exists():raise RuntimeError('Complete frozen extension data already exists')
    protocol=dict(date='2026-11-02',status='data_prepared_not_trained',scope='Retrospective cross-device development extension;TBM8project not certified;old baseline exposure retained',
        primary_direction=DIRECTIONS[0],secondary_direction=DIRECTIONS[1],choice_basis='Available source-before-target capacity and matching named six signals;no TBM8prediction scores used',
        input=['F','T','n','v','n_set','v_set','relative_time_minutes'],history_steps=4,horizon=[20,25],
        budgets=BUDGETS,source_train=5000,source_validation=800,target_validation=1000,target_evaluation=3000,
        source_cut='All source labels strictly before first TBM8history2024-03-05T15:03:00;80/20source active days then day-balanced sampling',
        target_sampling='Earliest100subset500subset1000query windows;validation rows1001..2000;day-balanced3000evaluation from rows2001..end;seed20261102',
        cost='100training uses1000extra validationlabels;allbudgets evaluation starts after common validation maturity;not first100contiguoussensor observations',
        normalization='Fixed earliest100target histories/labels;log1p6signals and standardized log torque increment;std floors.05;real relative time unchanged',
        eligibility='Capacity P0/P1commands6cohorts,same file,real4history,maxgap60s,nonoverlap,20..25s true label,retainfuturezeros',
        method='Same fixed four-group historical Fn/T correction hypothesis;source-onlyIQR and75pct thresholds,no new mechanism or adaptive threshold',
        intended_architectures=dict(base=3209,regime=3309,bias=3213,uniform=3309,random=3309,lstm=3257),
        intended_controls='Full2x2 G0/G1/R0/R1;source frozen;shared-source head reset/permutation;bias/uniform/random;LSTM/Ridge/HistGB at matched data budgets',
        intended_training='Same fixed sourceSmoothL1 and targetrawMAE/fixed100trainingmean optimization as twin56;five seeds42..46;no development tuning;separate execution code/record required',
        reporting='Both source directions and all3budgets separately;validation-based selection and paired day-block uncertainty;no independent-test or certified-twin claim',
        no_automatic_training=True,new_neural_fits=0,new_prediction_scores=0)
    if (DEST/'protocol.json').exists():
        assert json.loads((DEST/'protocol.json').read_text(encoding='utf-8'))==protocol,'Refusing to change existing protocol'
    else:write(DEST/'protocol.json',protocol)
    hashes={};coverage=[]
    for direction in DIRECTIONS:
        source,_=direction.split('_to_');folder=DEST/direction;folder.mkdir(exist_ok=True)
        target_windows=pd.read_csv(CAP/'TBM8_commands6_20s_windows.csv',parse_dates=['history_start','query_time','label_time'])
        origin=target_windows.history_start.iloc[0];records=[];a={}
        for machine,role in [(source,'source'),('TBM8','target')]:
            cp=CAP/f'{machine}_capacity.parquet';wp=CAP/f'{machine}_commands6_20s_windows.csv';hashes[str(cp)]=sha(cp);hashes[str(wp)]=sha(wp)
            d=pd.read_parquet(cp);w=pd.read_csv(wp,parse_dates=['history_start','query_time','label_time'])
            if role=='source':
                prior=w[w.label_time.lt(origin)];days=np.sort(prior.day.unique());cut=days[int(len(days)*.8)]
                pools={'source_train':prior[prior.day.lt(cut)],'source_validation':prior[prior.day.ge(cut)]}
                chosen={g:balanced(d,pool.query_row.to_numpy(int),5000 if g=='source_train' else 800,20261102) for g,pool in pools.items()}
            else:
                pools={f'target_train_{b}':w.iloc[:b] for b in BUDGETS};pools.update(target_validation=w.iloc[1000:2000],target_evaluation=w.iloc[2000:])
                chosen={g:(balanced(d,pool.query_row.to_numpy(int),3000,20261102) if g=='target_evaluation' else pool.query_row.to_numpy(int)) for g,pool in pools.items()}
            t=d.time.to_numpy(dtype='datetime64[ns]');v=d[['F','T','n','v','n_set','v_set']].to_numpy(float)
            for group,ix in chosen.items():
                selected=pools[group].set_index('query_row').loc[ix];lab=selected.label_row.to_numpy(int);h=ix[:,None]+np.arange(-3,1)[None,:]
                x=np.zeros((len(ix),4,7),np.float32);x[:,:,:6]=np.log1p(v[h]);x[:,:,6]=(t[h]-t[ix,None])/np.timedelta64(1,'m')
                assert d.command_candidate.to_numpy()[h].all() and np.isfinite(x).all()
                a[group+'_x']=x;a[group+'_truth']=v[lab,1];a[group+'_current_log_T']=np.log1p(v[ix,1]);a[group+'_y']=(np.log1p(v[lab,1])-a[group+'_current_log_T']).astype(np.float32)
                for j,(q,k) in enumerate(zip(ix,lab)):
                    records.append(dict(group=group,array_row=j,machine=machine,query_row=int(q),label_row=int(k),source_id=int(d.source_id.iloc[q]),history_start=str(d.time.iloc[q-3]),query_time=str(d.time.iloc[q]),label_time=str(d.time.iloc[k]),day=str(d.time.iloc[q].date())))
        tx=a['target_train_100_x'][:,:,:6].reshape(-1,6);mean=tx.mean(0);std=np.maximum(tx.std(0),.05)
        ym=float(a['target_train_100_y'].mean());ys=max(float(a['target_train_100_y'].std()),.05)
        for g in GROUPS:a[g+'_x'][:,:,:6]=(a[g+'_x'][:,:,:6]-mean)/std;a[g+'_y']=(a[g+'_y']-ym)/ys
        sx=a['source_train_x'][:,:,:6].astype(float);iqr=np.diff(np.quantile(sx.reshape(-1,6),[.25,.75],axis=0),axis=0)[0];scale=np.where(iqr>1e-8,iqr,1.)
        def score(x):
            delta=abs(x[:,-1,:6]-x[:,:3,:6].mean(1))/scale
            return np.c_[np.maximum(delta[:,0],delta[:,2]),delta[:,1]]
        threshold=np.quantile(score(sx),.75,axis=0)
        for g in GROUPS:
            s=score(a[g+'_x'].astype(float));a[g+'_regime']=2*(s[:,0]>threshold[0]).astype(int)+(s[:,1]>threshold[1]).astype(int)
        mf=pd.DataFrame(records)
        assert pd.to_datetime(mf[mf.group.str.startswith('source_')].label_time).max()<origin
        for roles in [['source_train','source_validation'],['target_train_1000','target_validation','target_evaluation']]:
            m=mf[mf.group.isin(roles)].sort_values('history_start')
            assert (pd.to_datetime(m.history_start).iloc[1:].to_numpy()>pd.to_datetime(m.label_time).iloc[:-1].to_numpy()).all()
        for g in GROUPS:
            m=mf[mf.group.eq(g)];coverage.append(dict(direction=direction,group=g,n=len(m),days=m.day.nunique(),first_history=m.history_start.min(),last_label=m.label_time.max(),future_zeros=int((a[g+'_truth']==0).sum())))
            assert np.allclose(np.maximum(0,np.expm1(a[g+'_current_log_T']+a[g+'_y']*ys+ym)),a[g+'_truth'],rtol=1e-5,atol=.05)
        np.savez_compressed(folder/'dataset.npz',**a);mf.to_csv(folder/'manifest.csv',index=False)
        write(folder/'data_config.json',dict(input_mean=mean.tolist(),input_std=std.tolist(),label_delta_mean=ym,label_delta_std=ys,target_loss_scale=max(float(a['target_train_100_truth'].mean()),1),target_first_history=str(origin)))
        write(folder/'group_config.json',dict(source_IQR=iqr.tolist(),scale=scale.tolist(),thresholds=threshold.tolist(),encoding={'0':'R1','1':'R3','2':'R2','3':'R4'}))
        for name in ['dataset.npz','manifest.csv','data_config.json','group_config.json']:hashes[str(folder/name)]=sha(folder/name)
    pd.DataFrame(coverage).to_csv(DEST/'coverage.csv',index=False)
    assert all(sha(p)==h for p,h in hashes.items())
    write(DEST/'preparation.json',dict(status='passed_data_preparation_only',input_hashes=hashes,protocol_sha256=sha(DEST/'protocol.json'),new_neural_fits=0,new_predictions=0,independent_test=False))
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)


if __name__=='__main__':main()
