"""Portable CPU inference for the retained TBM6->TBM5 regime source model.

Consumes one already-standardized four-observation window; no training data,
future labels, experimental cache, or training-script imports are needed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


class RetainedRegimeGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(5,24,batch_first=True)
        self.head=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,1))
        self.correction=nn.Linear(24,4)

    def forward(self,x,regime):
        h=self.encoder(x)[1][-1]
        return self.head(h).squeeze(-1)+self.correction(h).gather(1,regime[:,None]).squeeze(1)


def load_bundle(directory,seed=None):
    directory=Path(directory).resolve()
    cfg=json.loads((directory/'bundle_config.json').read_text(encoding='utf-8'))
    if cfg.get('format')!='tbm-retained-regime-v1':raise ValueError('Unsupported bundle format')
    if cfg.get('feature_order')!=['F','T','n','v','relative_time_minutes']:raise ValueError('Input order mismatch')
    seed=cfg['default_validation_selected_seed'] if seed is None else seed
    entry=next((r for r in cfg['weights'] if r['seed']==seed),None)
    if entry is None:raise ValueError('Seed absent from bundle')
    path=(directory/entry['path']).resolve()
    if not path.is_relative_to(directory):raise ValueError('Weight path outside bundle')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Weight SHA256 mismatch')
    model=RetainedRegimeGRU()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
    model.eval()
    if sum(p.numel() for p in model.parameters())!=3165:raise ValueError('Architecture parameter mismatch')
    return model,cfg,int(seed)


def prepare_window(frame,cfg):
    required=['time','machine','source_id','F','T','n','v']
    if any(c not in frame for c in required):raise ValueError('Required columns: '+','.join(required))
    if len(frame)!=4:raise ValueError('Exactly four real observations are required')
    if not frame.machine.astype(str).eq(cfg['target_machine']).all():raise ValueError('Wrong target machine for this bundle')
    if frame.source_id.isna().any() or frame.source_id.nunique()!=1:raise ValueError('History must come from one source file')
    t=pd.to_datetime(frame.time,errors='raise');dt=t.diff().dt.total_seconds().iloc[1:]
    if not (dt.gt(0)&dt.le(60)).all():raise ValueError('Time must increase with gaps <=60 seconds')
    values=frame[['F','T','n','v']].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('History signals must be finite and nonnegative')
    if not (values[-1]>0).all():raise ValueError('Current observation must be active')
    if (values[:,0]>60000).any() or (values[:,1]>12000).any() or (values[:,2]>12).any() or (values[:,3]>250).any():
        raise ValueError('Window exceeds the frozen numeric qualification limits')
    if 'valid_core' in frame and not frame.valid_core.eq(True).all():raise ValueError('Invalid preprocessed core window')
    mean=np.asarray(cfg['normalization']['input_mean'],np.float32);std=np.asarray(cfg['normalization']['input_std'],np.float32)
    if mean.shape!=(4,) or std.shape!=(4,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError('Invalid bundle normalization')
    x=np.zeros((1,4,5),np.float32);x[0,:,:4]=(np.log1p(values).astype(np.float32)-mean)/std
    x[0,:,4]=(t.to_numpy(dtype='datetime64[ns]')-t.iloc[-1].to_datetime64())/np.timedelta64(1,'m')
    scale=np.asarray(cfg['regime']['scale'],float);threshold=np.asarray(cfg['regime']['thresholds'],float)
    if scale.shape!=(4,) or threshold.shape!=(2,) or (scale<=0).any():raise ValueError('Invalid regime scale/thresholds')
    signal=x[0,:,:4].astype(float);difference=abs(signal[-1]-signal[:3].mean(0))/scale
    regime=int(2*(max(difference[0],difference[2])>threshold[0])+(difference[1]>threshold[1]))
    return x,regime,float(values[-1,1]),str(t.iloc[-1])


def predict_window(model,cfg,frame,seed):
    x,regime,current,query=prepare_window(frame,cfg)
    norm=cfg['normalization']
    with torch.no_grad():
        z=model(torch.from_numpy(x),torch.tensor([regime],dtype=torch.long))
        future_log=torch.tensor([np.log1p(current)],dtype=torch.float32)+z*norm['label_delta_std']+norm['label_delta_mean']
        value=float(torch.expm1(future_log.clamp(-20,20)).clamp(min=0)[0])
    return dict(target_machine=cfg['target_machine'],source_machine=cfg['source_machine'],query_time=query,
        nominal_horizon_seconds=20,label_horizon_seconds=[20,25],regime=cfg['regime']['encoding'][str(regime)],
        prediction=value,persistence=current,seed=seed,weight_mode='joint_source_frozen')


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True,type=Path);p.add_argument('--input',required=True,type=Path)
    p.add_argument('--seed',type=int);p.add_argument('--output',type=Path);args=p.parse_args();torch.set_num_threads(1)
    model,cfg,seed=load_bundle(args.bundle,args.seed)
    result=predict_window(model,cfg,pd.read_csv(args.input),seed)
    content=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(content+'\n',encoding='utf-8')
    print(content)


if __name__=='__main__':main()
