"""Nested target budgets while holding source weights and100sample scaling fixed."""
import hashlib
import json
import numpy as np
import pandas as pd
from prepare_response_transfer import OUT, SOURCE, DEST as BASE, FIELDS, eligible, thin, balanced

DEST=OUT/'response_budget_v1';BUDGETS=[100,500,1000]


def main():
    DEST.mkdir(exist_ok=True);raw=np.load(BASE/'dataset.npz');cfg=json.loads((BASE/'data_config.json').read_text())
    original=pd.read_csv(BASE/'manifest.csv');ec=json.loads((OUT/'engineering_transfer_v1/data_config.json').read_text())
    paths=[SOURCE/'TBM9_commands.parquet',BASE/'dataset.npz',BASE/'data_config.json',BASE/'manifest.csv']
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    d=pd.read_parquet(paths[0]);indices,future,phase=eligible(d,np.datetime64(ec['validation_start']),np.datetime64(ec['evaluation_start']))
    pool=thin(d,indices[phase[indices]=='train'],future);chosen={k:balanced(d,pool,k,20261030) for k in BUDGETS}
    assert np.array_equal(chosen[100],original[original.group.eq('target_train')].query_row)
    assert set(chosen[100])<=set(chosen[500])<=set(chosen[1000])
    t=d.time.to_numpy(dtype='datetime64[ns]');values=d[FIELDS].to_numpy(float);a={};manifest=[]
    for budget,ix in chosen.items():
        h=ix[:,None]+np.arange(-3,1)[None,:];x=np.zeros((len(ix),4,7),dtype=np.float32)
        x[:,:,:6]=(np.log1p(values[h])-np.array(cfg['input_mean']))/np.array(cfg['input_std']);x[:,:,6]=(t[h]-t[ix,None])/np.timedelta64(1,'s')/60
        current=np.log1p(d['T'].iloc[ix].to_numpy());truth=d['T'].iloc[future[ix]].to_numpy();y=(np.log1p(truth)-current-cfg['label_delta_mean'])/cfg['label_delta_std']
        a[f'x_{budget}']=x;a[f'y_{budget}']=y.astype(np.float32)
        for j,i in enumerate(ix):manifest.append(dict(budget=budget,array_row=j,query_row=int(i),label_row=int(future[i]),
            query_time=str(d.time.iloc[i]),history_start=str(d.time.iloc[i-3]),label_time=str(d.time.iloc[future[i]]),source_id=int(d.source_id.iloc[i]),day=str(d.time.iloc[i].date()),truth=float(truth[j])))
    assert np.allclose(a['x_100'],raw['target_train_x'],atol=2e-6) and np.allclose(a['y_100'],raw['target_train_y'],atol=2e-6)
    for name in ['target_validation_x','target_validation_y','target_validation_truth','target_validation_current_log_T','target_evaluation_x','target_evaluation_y','target_evaluation_truth','target_evaluation_current_log_T']:a[name]=raw[name]
    np.savez_compressed(DEST/'dataset.npz',**a);mf=pd.DataFrame(manifest);mf.to_csv(DEST/'training_manifest.csv',index=False)
    (DEST/'data_config.json').write_text(json.dumps(dict(input_hashes=hashes,budgets=BUDGETS,nested=True,
        fixed_scaling='Original100training sample scaling for all budgets;100sample subset belongs to every training budget',
        heldout='Identical original1000target validation and3000target evaluation windows',
        source_weights='Same previously learned source checkpoints; no new source pretraining',
        sampling='Same nonoverlap and day-balanced fixed sampling; no outcome-based selection',
        limitation='Budget sensitivity in an explored one-pair replay; label budget counts training examples, validation1000labels remain additional'),indent=2),encoding='utf-8')
    assert all(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    print(mf.groupby('budget').agg(windows=('array_row','size'),days=('day','nunique'),first=('query_time','min'),last_label=('label_time','max')).to_string(),flush=True)


if __name__=='__main__':main()
