"""Fixed mainstream baselines on the existing bidirectional torque queues.

The prepare phase freezes all choices before fitting. No model search follows
development results. Existing GRU results are replayed, never retrained.
"""
import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn

from regime_prediction import (OUT, DIRECTIONS, GROUPS, SEEDS, fit_model,
                               load_data, sha, write)
from train_response_transfer import seed_all

DEST=OUT/'prediction_benchmarks_v1'
OLD=OUT/'regime_prediction_v1'
TREE_STAGES=['target_only','source_frozen','balanced_pool']


class LSTMPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(7,21,batch_first=True)
        self.head=nn.Sequential(nn.Linear(21,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,x,r=None):
        h=self.lstm(x)[1][0][-1]
        return self.head(h).squeeze(-1)


def restore(z, current, cfg):
    return np.maximum(0,np.expm1(np.clip(current+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))


def neural_predict(model,x,current,cfg):
    model.eval()
    with torch.no_grad():
        z=np.concatenate([model(torch.tensor(x[i:i+512],dtype=torch.float32)).numpy() for i in range(0,len(x),512)])
    return restore(z,current,cfg)


def statistical_z(pack,x):
    xx=x.reshape(len(x),-1)
    if pack['model_name']=='ridge': return pack['estimator'].predict(xx)
    for iteration,z in enumerate(pack['estimator'].staged_predict(xx),1):
        if iteration==pack['selected_iteration']: return z
    raise RuntimeError('Missing selected boosting iteration')


def prepare():
    DEST.mkdir(exist_ok=True)
    if (DEST/'protocol.json').exists(): raise RuntimeError('Refusing to overwrite frozen protocol')
    assert json.loads((OLD/'verification.json').read_text())['status']=='passed'
    protocol=dict(date='2026-11-02',task='20..25s torque prediction, existing exposed bidirectional development queues',
        independent_test=False,seeds=SEEDS,directions=DIRECTIONS,
        budgets=dict(source_train=5000,source_validation=800,target_train=100,target_validation=1000,target_evaluation=3000),
        inputs='Exactly existing4x7 standardized log1p histories and true relative time. Statistical models flatten the same28values, with no extra features. Normalizers unchanged from target100.',
        outputs='All models predict the same standardized log1p torque increment; use original inverse/nonnegative bound. No future inputs or removed zero labels.',
        lstm='Single layer7->21 LSTM, Linear21->32 GELU Linear32->1;3257parameters versus GRU3209. Hidden21 fixed by parameter count, not validation/development. No attention/extra features.',
        neural_fit='Reuse exact regime_prediction.fit_model. Source SmoothL1,lr.001,batch128,max60,patience10; target rawMAE,lr.0005,batch16,max100,patience15,epoch0eligible;AdamW wd.0001 clip1; validation only.',
        neural_stages=['source_pretrain','source_frozen','target_only','finetune'],
        statistical_models=['ridge','histgb'],statistical_stages=TREE_STAGES,
        ridge='One fixed alpha1.0,fit_interceptTrue,svd; squared loss standardized log increment; no hyperparameter selection, no target validation fitting.',
        histgb='absolute_error standardized log increment,lr.1,7leaves,min10leaf,L2.1,maxbins255,early_stoppingFalse,random_state42. One fixed boost trajectory: source60/target100rounds. External raw validationMAE prefix selection,patience10source/15target. Full trajectory computed once but prediction uses only selected prefix; not an adaptive extension.',
        statistical_sampling='No bootstrap/subsampling: deterministic models fitted once per direction/stage, not five duplicated seed experiments.',
        balanced_pool='Source5000+target100, weights(source)=5100/(2*5000),weights(target)=5100/(2*100), equal total domain weight, mean weight1. No increase of target label budget. This is data pooling, not parameter transfer or neural fine-tuning.',
        selectors='All comparisons use raw target validationMAE; tree source prefix uses raw source validationMAE. Ridge fixed. Neural source selection uses its historicalSmoothL1 protocol. Equal data/inputs/evaluation, not identical algorithm-specific losses, training compute, or search complexity.',
        original_gru='Reuse base frozen/adapted/target_only five seeds from regime_prediction_v1; exact MAE-target-fitting protocol. Do not use olderSmoothL1target checkpoints for ranking.',
        primary='Full rawMAE tables,RMSE,R2,persistence skill,day/month and four historical group errors, paired day-block intervals. No new contribution based solely on best development model.',
        deployment_selection='Choose algorithm/stage by mean target validationMAE among prespecified entries, lexicographic model/stage ties; neural single replay checkpoint by validation only. Development reported after fixed selection, no revision.',
        planned_new_neural_fits=30,planned_statistical_fits=12,reused_gru_prediction_checkpoints=30,
        previous_neural_total=621,new_neural_total=651,
        failure_boundary='Regime/direction/physics branches remain closed. Baseline results do not trigger new structural search. No current exposed windows renamed independent tests.',
        methodology_sources=['https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html',
            'https://scikit-learn.org/1.2/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html'])
    write(DEST/'protocol.json',protocol)
    hashes={}
    for direction in DIRECTIONS:
        folder=DEST/direction
        for name in ['models','logs','predictions']: (folder/name).mkdir(parents=True,exist_ok=True)
        base=OUT/'power_transport_v1'/direction
        for name in ['dataset.npz','data_config.json','manifest.csv']:hashes[str(base/name)]=sha(base/name)
        for name in ['groups.npz','group_config.json']:hashes[str(OLD/direction/name)]=sha(OLD/direction/name)
        for seed in SEEDS:
            for stage in ['frozen','adapted','target_only']:
                for sub,ext in [('models','pt'),('predictions','csv')]:
                    p=OLD/direction/sub/f'base_{stage}_{seed}.{ext}'
                    hashes[str(p)]=sha(p)
        a,cfg,mf=load_data(direction)
        assert [len(a[g+'_x']) for g in GROUPS]==[5000,800,100,1000,3000]
        model=LSTMPredictor();assert sum(p.numel() for p in model.parameters())==3257
        with torch.no_grad(): assert model(torch.tensor(a['target_train_x'][:8])).shape==(8,)
        # Reuse completed lineage verification; require byte-identical datasets.
        oldprep=json.loads((OLD/'preparation.json').read_text())
        for name in ['dataset.npz','data_config.json','manifest.csv']:
            p=str(base/name);assert sha(p)==oldprep['input_hashes'][p]
    for name in ['regime_prediction.py','train_response_transfer.py','prediction_benchmarks.py']:
        p=Path(__file__).resolve().parent/name;hashes[str(p)]=sha(p)
    write(DEST/'preparation.json',dict(status='passed',input_hashes=hashes,protocol_hash=sha(DEST/'protocol.json'),
        lstm_parameters=3257,gru_parameters=3209,relative_parameter_difference=48/3209,
        python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
    print('Protocol frozen; two directions,30new neural fits,12statistical fits,30GRU checkpoint replays.',flush=True)


def save_predictions(direction,name,stage,seed,predict,a,mf):
    rows=[]
    ids=dict(np.load(OLD/direction/'groups.npz'))
    for g in GROUPS[-2:]:
        pred=predict(g);m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
        assert np.isfinite(pred).all() and (pred>=0).all()
        for i,p in enumerate(pred):
            rows.append(dict(direction=direction,model=name,stage=stage,seed=seed,group=g,array_row=i,
                day=m.day.iloc[i],query_time=m.query_time.iloc[i],regime=int(ids[g][i]),truth=float(a[g+'_truth'][i]),
                prediction=float(p),persistence=float(np.expm1(a[g+'_current_log_T'][i]))))
    path=DEST/direction/'predictions'/f'{name}_{stage}_{seed}.csv'
    pd.DataFrame(rows).to_csv(path,index=False)


def fit_statistical(name,stage,a,cfg):
    if stage=='source_frozen': train=['source_train']; vg='source_validation'
    elif stage=='target_only':train=['target_train'];vg='target_validation'
    else:train=['source_train','target_train'];vg='target_validation'
    x=np.concatenate([a[g+'_x'].reshape(len(a[g+'_x']),-1) for g in train]);y=np.concatenate([a[g+'_y'] for g in train])
    w=np.ones(len(x)) if len(train)==1 else np.r_[np.full(5000,5100/10000),np.full(100,5100/200)]
    if name=='ridge':
        model=Ridge(alpha=1.,solver='svd').fit(x,y,sample_weight=w)
        return dict(model_name=name,estimator=model,train_groups=train,selected_iteration=None),[]
    rounds=60 if stage=='source_frozen' else 100
    model=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.1,max_iter=rounds,
        max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=.1,max_bins=255,early_stopping=False,random_state=42)
    model.fit(x,y,sample_weight=w)
    log=[];best=float('inf');selected=None;stale=0
    for iteration,z in enumerate(model.staged_predict(a[vg+'_x'].reshape(len(a[vg+'_x']),-1)),1):
        val=float(abs(restore(z,a[vg+'_current_log_T'],cfg)-a[vg+'_truth']).mean())
        log.append(dict(iteration=iteration,validation_MAE=val))
        if val<best-1e-6:best=val;selected=iteration;stale=0
        else:stale+=1
        if stale>=(10 if stage=='source_frozen' else 15):break
    return dict(model_name=name,estimator=model,train_groups=train,selected_iteration=selected,selected_validation_MAE=best,selection_group=vg),log


def train():
    prep=json.loads((DEST/'preparation.json').read_text())
    assert sha(DEST/'protocol.json')==prep['protocol_hash']
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    if (DEST/'run_complete.json').exists():
        print('Completed run unchanged; use verification to replay.');return
    started=time.perf_counter()
    for direction in DIRECTIONS:
        a,cfg,mf=load_data(direction);folder=DEST/direction
        data={k:torch.tensor(v,dtype=torch.float32) for k,v in a.items()}
        ids={g:torch.zeros(len(a[g+'_x']),dtype=torch.long) for g in GROUPS}
        for seed in SEEDS:
            for stage in ['source_pretrain','source_frozen','target_only','finetune']:
                path=folder/'models'/f'lstm_{stage}_{seed}.pt'
                seed_all(seed); model=LSTMPredictor()
                if path.exists():model.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
                else:
                    if stage in ['source_frozen','finetune']:
                        model.load_state_dict(torch.load(folder/'models'/f'lstm_source_pretrain_{seed}.pt',weights_only=True)['state_dict'])
                    meta=dict(epochs=0,best_epoch=0)
                    if stage!='source_frozen':
                        log,ep,initial=fit_model(model,data,ids,cfg,'source' if stage=='source_pretrain' else 'target',seed)
                        pd.DataFrame(log).to_csv(folder/'logs'/f'lstm_{stage}_{seed}.csv',index=False)
                        meta=dict(epochs=len(log),best_epoch=ep,initial_objective=initial)
                    torch.save(dict(model='lstm',stage=stage,seed=seed,state_dict=model.state_dict(),**meta),path)
                if stage!='source_pretrain':
                    save_predictions(direction,'lstm',stage,seed,lambda g:neural_predict(model,a[g+'_x'],a[g+'_current_log_T'],cfg),a,mf)
                print(direction,'lstm',stage,seed,'seconds',round(time.perf_counter()-started,1),flush=True)
        for name in ['ridge','histgb']:
            for stage in TREE_STAGES:
                path=folder/'models'/f'{name}_{stage}.joblib'
                if path.exists():pack=joblib.load(path)
                else:
                    pack,log=fit_statistical(name,stage,a,cfg);joblib.dump(pack,path)
                    if log:pd.DataFrame(log).to_csv(folder/'logs'/f'{name}_{stage}.csv',index=False)
                save_predictions(direction,name,stage,-1,lambda g:restore(statistical_z(pack,a[g+'_x']),a[g+'_current_log_T'],cfg),a,mf)
                print(direction,name,stage,'seconds',round(time.perf_counter()-started,1),flush=True)
        for seed in SEEDS:
            for original,stage in [('frozen','source_frozen'),('adapted','finetune'),('target_only','target_only')]:
                old=pd.read_csv(OLD/direction/'predictions'/f'base_{original}_{seed}.csv')
                save_predictions(direction,'gru',stage,seed,lambda g:old[old.group.eq(g)].sort_values('array_row').prediction.to_numpy(),a,mf)
        save_predictions(direction,'persistence','current',-1,lambda g:np.expm1(a[g+'_current_log_T']),a,mf)
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    write(DEST/'run_complete.json',dict(status='completed',new_neural_fits=30,statistical_fits=12,reused_gru_checkpoints=30,elapsed_seconds=time.perf_counter()-started,protocol_hash=prep['protocol_hash']))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','train'])
    args=parser.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2): (prepare if args.phase=='prepare' else train)()
