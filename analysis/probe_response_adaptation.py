"""Locate adaptation changes before adding a machine-difference mechanism."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_response_transfer import ResponseModel, x_for, SEEDS
from prepare_response_transfer import DEST as SOURCE

DEST=SOURCE.parent/'response_adapter_v1'


def main():
    torch.set_num_threads(2);DEST.mkdir(exist_ok=True);raw=dict(np.load(SOURCE/'dataset.npz'));cfg=json.loads((SOURCE/'data_config.json').read_text())
    metrics=[];drift=[];hashes={}
    for seed in SEEDS:
        paths=[SOURCE/'models'/f'pretrain_full_{seed}.pt',SOURCE/'models'/f'transfer_full_{seed}.pt']
        for path in paths:hashes[str(path.relative_to(SOURCE))]=hashlib.sha256(path.read_bytes()).hexdigest()
        pre=torch.load(paths[0],weights_only=True)['state_dict'];post=torch.load(paths[1],weights_only=True)['state_dict']
        for component in ['gru','head']:
            keys=[k for k in pre if k.startswith(component+'.')]
            scale=sum(float((pre[k]**2).sum()) for k in keys)**.5;change=sum(float(((post[k]-pre[k])**2).sum()) for k in keys)**.5
            drift.append(dict(seed=seed,component=component,relative_parameter_change=change/max(scale,1e-12)))
        for kind in ['source_zero_shot','ordinary_full_finetune','source_encoder_target_head','target_encoder_source_head']:
            state=copy.deepcopy(pre if kind=='source_zero_shot' else post)
            if kind=='source_encoder_target_head':state.update({k:v for k,v in pre.items() if k.startswith('gru.')})
            if kind=='target_encoder_source_head':state.update({k:v for k,v in pre.items() if k.startswith('head.')})
            model=ResponseModel();model.load_state_dict(state);model.eval()
            for split in ['validation','evaluation']:
                group='target_'+split;x=x_for(raw,group,'full')
                with torch.no_grad():z=np.concatenate([model(x[i:i+512]).numpy() for i in range(0,len(x),512)])
                pred=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)));err=pred-raw[group+'_truth']
                metrics.append(dict(model=kind,seed=seed,split=split,MAE=float(abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2)))))
    pd.DataFrame(metrics).to_csv(DEST/'component_probe_metrics.csv',index=False);pd.DataFrame(drift).to_csv(DEST/'parameter_drift.csv',index=False)
    summary=pd.DataFrame(metrics).groupby(['model','split']).MAE.agg(['mean','std']);summary.to_csv(DEST/'component_probe_summary.csv')
    (DEST/'probe_config.json').write_text(json.dumps(dict(checkpoint_hashes=hashes,trained_models=0,
        note='Hybrids swap existing parameter blocks without refitting. Descriptive dependence, not proof of independent mechanisms.'),indent=2),encoding='utf-8')
    print(summary.to_string());print(pd.DataFrame(drift).groupby('component').relative_parameter_change.agg(['mean','min','max']).to_string())


if __name__=='__main__':main()
