"""Portable inference parity and rejection checks; no research fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from predict_retained_regime import load_bundle,predict_window,prepare_window

ROOT=Path(__file__).resolve().parents[1];RELEASE=ROOT/'releases/2026-11-03'


def main():
    torch.set_num_threads(1);bundle=RELEASE/'retained_model'
    task=ROOT/'analysis/outputs/twin56_regime_v1/TBM6_to_TBM5'
    a=dict(np.load(task/'dataset.npz'));mf=pd.read_csv(task/'manifest.csv')
    raw=pd.read_parquet(ROOT/'analysis/outputs/data_capacity_v1/TBM5_capacity.parquet');checks=0
    for seed in range(42,47):
        model,cfg,_=load_bundle(bundle,seed)
        saved=pd.read_csv(task/'predictions'/f'RS_{seed}.csv',float_precision='round_trip')
        for group in ['target_validation','target_evaluation']:
            m=mf[mf.group.eq(group)].sort_values('array_row').reset_index(drop=True)
            indexes=set(np.linspace(0,len(m)-1,16,dtype=int))
            for r in range(4):indexes.add(int(np.flatnonzero(a[group+'_regime']==r)[0]))
            for i in sorted(indexes):
                q=int(m.iloc[i].query_row);frame=raw.iloc[q-3:q+1][['time','machine','source_id','F','T','n','v']]
                x,regime,_,_=prepare_window(frame,cfg)
                assert np.array_equal(x[0],a[group+'_x'][i]) and regime==int(a[group+'_regime'][i])
                result=predict_window(model,cfg,frame,seed)
                original=float(saved[saved.group.eq(group)&saved.array_row.eq(i)].prediction.iloc[0])
                assert np.isclose(result['prediction'],original,rtol=2e-5,atol=.02)
                checks+=1
    frame=pd.read_csv(bundle/'example_window.csv');model,cfg,seed=load_bundle(bundle)
    result=predict_window(model,cfg,frame,seed)
    invalid=[]
    wrong=frame.copy();wrong['machine']='TBM9';invalid.append(wrong)
    gap=frame.copy();gap['time']=['2024-01-01 00:00:00','2024-01-01 00:02:00','2024-01-01 00:02:10','2024-01-01 00:02:20'];invalid.append(gap)
    bad=frame.copy();bad.iloc[0,bad.columns.get_loc('T')]=-1;invalid.append(bad)
    invalid.append(frame.iloc[:3])
    for f in invalid:
        try:prepare_window(f,cfg)
        except ValueError:pass
        else:raise AssertionError('Invalid input accepted')
    record=dict(status='passed',portable_prediction_parity_checks=checks,invalid_window_rejections=len(invalid),
        default_seed=seed,default_seed_selection='targetvalidationonly',new_neural_fits=0,example=result)
    (RELEASE/'handoff_verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
