"""Independent TBM8 extension data checks. Does not fit/evaluate predictors."""
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'analysis/outputs/tbm8_extension_v1';CAP=ROOT/'analysis/outputs/data_capacity_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    prep=json.loads((DEST/'preparation.json').read_text(encoding='utf-8'))
    assert all(sha(p)==h for p,h in prep['input_hashes'].items()) and sha(DEST/'protocol.json')==prep['protocol_sha256']
    checks=[]
    for direction in ['TBM10_to_TBM8','TBM9_to_TBM8']:
        folder=DEST/direction;a=dict(np.load(folder/'dataset.npz'));cfg=json.loads((folder/'data_config.json').read_text(encoding='utf-8'))
        mf=pd.read_csv(folder/'manifest.csv');raw={m:pd.read_parquet(CAP/f'{m}_capacity.parquet') for m in direction.split('_to_')}
        sx=a['source_train_x'][:,:,:6].astype(float);iqr=np.quantile(sx.reshape(-1,6),.75,axis=0)-np.quantile(sx.reshape(-1,6),.25,axis=0);scale=np.where(iqr>1e-8,iqr,1.)
        def score(x):
            z=abs(x[:,-1,:6]-x[:,:3,:6].mean(1))/scale
            return np.c_[np.maximum(z[:,0],z[:,2]),z[:,1]]
        threshold=np.quantile(score(sx),.75,axis=0)
        gc=json.loads((folder/'group_config.json').read_text(encoding='utf-8'));assert np.array_equal(threshold,np.array(gc['thresholds']))
        for group,m in mf.groupby('group'):
            m=m.sort_values('array_row');d=raw[m.machine.iloc[0]];q=m.query_row.to_numpy(int);lab=m.label_row.to_numpy(int);hist=q[:,None]+np.arange(-3,1)[None,:]
            values=d[['F','T','n','v','n_set','v_set']].to_numpy(float);time=d.time.to_numpy(dtype='datetime64[ns]')
            expected=(np.log1p(values[hist])-np.array(cfg['input_mean']))/np.array(cfg['input_std'])
            assert np.allclose(expected,a[group+'_x'][:,:,:6],atol=3e-5,rtol=1e-5)
            assert np.allclose((time[hist]-time[q,None])/np.timedelta64(1,'m'),a[group+'_x'][:,:,6],atol=1e-6)
            assert np.array_equal(values[lab,1],a[group+'_truth']) and d.command_candidate.to_numpy()[hist].all()
            assert np.array_equal(np.searchsorted(time,time[q]+np.timedelta64(20,'s')),lab)
            assert ((time[lab]-time[q])/np.timedelta64(1,'s')<=25).all()
            sc=score(a[group+'_x'].astype(float));r=2*(sc[:,0]>threshold[0]).astype(int)+(sc[:,1]>threshold[1]).astype(int)
            assert np.array_equal(r,a[group+'_regime'])
            checks.append(dict(direction=direction,group=group,n=len(m),passed=True))
        target=mf[mf.machine.eq('TBM8')];origin=pd.to_datetime(target.history_start).min()
        assert pd.to_datetime(mf[mf.group.str.startswith('source_')].label_time).max()<origin
        base=mf[mf.group.eq('target_train_1000')].sort_values('array_row').query_row.to_numpy()
        for n in [100,500]:assert np.array_equal(base[:n],mf[mf.group.eq(f'target_train_{n}')].sort_values('array_row').query_row.to_numpy())
        all_windows=pd.read_csv(CAP/'TBM8_commands6_20s_windows.csv')
        assert np.array_equal(base,all_windows.query_row.iloc[:1000].to_numpy())
        assert np.array_equal(mf[mf.group.eq('target_validation')].sort_values('array_row').query_row.to_numpy(),all_windows.query_row.iloc[1000:2000].to_numpy())
        train=raw['TBM8'];q=base[:100];hist=q[:,None]+np.arange(-3,1)[None,:]
        tx=np.log1p(train[['F','T','n','v','n_set','v_set']].to_numpy(float)[hist]).astype(np.float32).reshape(-1,6)
        assert np.allclose(tx.mean(0),cfg['input_mean'],atol=2e-5) and np.allclose(np.maximum(tx.std(0),.05),cfg['input_std'],atol=2e-5)
    pd.DataFrame(checks).to_csv(DEST/'data_reconstruction_checks.csv',index=False)
    result=dict(status='passed_data_only',directions=2,groups_checked=len(checks),source_mature_before_target_start=True,nested_chronological_budgets=True,
        raw_inputs_reconstructed=True,new_neural_fits=0,new_prediction_scores=0,independent_test=False,
        warning='Target validation/evaluation sampled labels contain zero stop events;cannot evaluate stop-event accuracy on this prepared sample.')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)


if __name__=='__main__':main()
