"""One frozen power-covariant transport trial; original3209parameter GRU."""
import copy,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_response_transfer import ResponseModel,fit,seed_all
from prepare_power_transport import OUT,DEST,GROUPS

SEEDS=[42,43,44,45,46]
KINDS=['target_only','plain_finetune','power_transport2','untied_F_T2','free_coordinates4','output_affine2']


class Predictor(nn.Module):
    def __init__(self,core,kind,cfg,statistics):
        super().__init__();self.core=core;self.kind=kind
        for p in core.parameters():p.requires_grad_(kind in ['target_only','plain_finetune'])
        if kind=='output_affine2':self.calib=nn.Parameter(torch.tensor([1.,0.]))
        elif kind in ['power_transport2','untied_F_T2']:self.calib=nn.Parameter(torch.zeros(2))
        elif kind=='free_coordinates4':self.calib=nn.Parameter(torch.zeros(4))
        else:self.register_parameter('calib',None)
        self.register_buffer('mean',torch.tensor(cfg['input_mean'],dtype=torch.float32))
        self.register_buffer('std',torch.tensor(cfg['input_std'],dtype=torch.float32))
        self.ym=cfg['label_delta_mean'];self.ys=cfg['label_delta_std']
        for k,v in statistics.items():self.register_buffer(k,v.clone())

    def gains(self):
        zero=torch.zeros((),dtype=self.mean.dtype)
        if self.kind=='power_transport2':
            u,w=self.calib;return torch.stack([u,u+w,zero,w,zero,w])
        if self.kind=='untied_F_T2':
            u,w=self.calib;return torch.stack([u,w,zero,zero,zero,zero])
        if self.kind=='free_coordinates4':
            f,t,n,v=self.calib;return torch.stack([f,t,n,v,n,v])
        return torch.zeros(6)

    def forward(self,x,current):
        if self.kind=='domain_zscore':
            z=x.clone();z[:,:,:6]=self.smu+(x[:,:,:6]-self.tmu)*self.ssd/self.tsd
            ld=self.core(z)*self.ys+self.ym
            future_source_log=z[:,-1,1]*self.std[1]+self.mean[1]+ld
            future_source_z=(future_source_log-self.mean[1])/self.std[1]
            future_target_z=self.tmu[1]+(future_source_z-self.smu[1])*self.tsd[1]/self.ssd[1]
            return torch.expm1(torch.clamp(future_target_z*self.std[1]+self.mean[1],-20,20)).clamp(min=0)
        if self.kind in ['power_transport2','untied_F_T2','free_coordinates4']:
            lg=self.gains();rawlog=x[:,:,:6]*self.std+self.mean
            q=torch.expm1(rawlog).clamp(min=0)
            shift=torch.log1p(q*torch.exp(lg))-torch.log1p(q)
            z=x.clone();z[:,:,:6]=x[:,:,:6]+shift/self.std
            ld=self.core(z)*self.ys+self.ym
            torque_source=torch.expm1(torch.clamp(current+shift[:,-1,1]+ld,-20,20))
            return (torque_source/torch.exp(lg[1])).clamp(min=0)
        ld=self.core(x)*self.ys+self.ym
        if self.kind=='output_affine2':ld=self.calib[0]*ld+self.calib[1]
        return torch.expm1(torch.clamp(current+ld,-20,20)).clamp(min=0)


def infer(model,x,current):
    model.eval()
    with torch.no_grad():return torch.cat([model(x[i:i+512],current[i:i+512]) for i in range(0,len(x),512)])


def adapt(model,x,current,truth,vx,vc,vt,seed):
    seed_all(seed);params=[p for p in model.parameters() if p.requires_grad]
    lowdim=model.calib is not None;opt=torch.optim.AdamW(params,lr=.02 if lowdim else .0005,weight_decay=.0001)
    best=float(abs(infer(model,vx,vc)-vt).mean());initial=best;state=copy.deepcopy(model.state_dict());bestepoch=0;stale=0;log=[]
    scale=truth.mean().clamp(min=1)
    for epoch in range(1,101):
        model.train();order=np.random.permutation(len(x));total=0.
        for start in range(0,len(x),16):
            ix=order[start:start+16];opt.zero_grad();pred=model(x[ix],current[ix]);loss=abs(pred-truth[ix]).mean()/scale
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(params,1);opt.step();total+=float(loss.detach())*len(ix)
        val=float(abs(infer(model,vx,vc)-vt).mean());log.append(dict(epoch=epoch,normalized_train_MAE=total/len(x),validation_MAE=val))
        if val<best-1e-6:best=val;state=copy.deepcopy(model.state_dict());bestepoch=epoch;stale=0
        else:stale+=1
        if stale>=15:break
    model.load_state_dict(state);return model,log,bestepoch,initial


def main():
    torch.set_num_threads(2);started=time.perf_counter();pp=DEST/'protocol.json';ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    metrics=[];predictions=[];stages=[];parameters=[];sensitivity=[]
    for direction in ['TBM10_to_TBM9','TBM9_to_TBM10']:
        folder=DEST/direction
        for name in ['models','logs']:(folder/name).mkdir(exist_ok=True)
        a=dict(np.load(folder/'dataset.npz'));cfg=json.loads((folder/'data_config.json').read_text());mf=pd.read_csv(folder/'manifest.csv')
        x={g:torch.tensor(a[g+'_x'],dtype=torch.float32) for g in GROUPS};y={g:torch.tensor(a[g+'_y'],dtype=torch.float32) for g in GROUPS}
        current={g:torch.tensor(a[g+'_current_log_T'],dtype=torch.float32) for g in GROUPS};truth={g:torch.tensor(a[g+'_truth'],dtype=torch.float32) for g in GROUPS}
        sf=x['source_train'][:,:,:6].reshape(-1,6);tf=x['target_train'][:,:,:6].reshape(-1,6)
        stats=dict(smu=sf.mean(0),ssd=sf.std(0,unbiased=False).clamp(min=.05),tmu=tf.mean(0),tsd=tf.std(0,unbiased=False).clamp(min=.05))
        change={g:torch.sqrt(torch.mean(torch.diff(x[g][:,:,[2,3]],dim=1)**2,dim=2)).amax(1) for g in GROUPS}
        motion_threshold=float(torch.quantile(change['target_train'],.75))
        for seed in SEEDS:
            seed_all(seed);source=ResponseModel()
            if direction=='TBM10_to_TBM9':
                path=OUT/'response_transfer_v1/models'/f'pretrain_full_{seed}.pt'
                source.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
                stages.append(dict(direction=direction,seed=seed,kind='source_reuse',epochs=0,best_epoch=0,neural_fit=False,lowdim_fit=False))
            else:
                source,log,ep,initial=fit(source,x['source_train'],y['source_train'],x['source_validation'],y['source_validation'],60,10,.001,128,False)
                torch.save(dict(state_dict=source.state_dict(),seed=seed),folder/'models'/f'source_{seed}.pt')
                pd.DataFrame(log).to_csv(folder/'logs'/f'source_{seed}.csv',index=False)
                stages.append(dict(direction=direction,seed=seed,kind='source_pretrain',epochs=len(log),best_epoch=ep,neural_fit=True,lowdim_fit=False))
            source_state=copy.deepcopy(source.state_dict())
            for kind in ['source_frozen','domain_zscore']+KINDS:
                seed_all(seed);core=ResponseModel()
                if kind!='target_only':core.load_state_dict(source_state)
                model=Predictor(core,kind,cfg,stats)
                if kind in KINDS:
                    model,log,ep,initial=adapt(model,x['target_train'],current['target_train'],truth['target_train'],x['target_validation'],current['target_validation'],truth['target_validation'],seed)
                    pd.DataFrame(log).to_csv(folder/'logs'/f'{kind}_{seed}.csv',index=False)
                    stages.append(dict(direction=direction,seed=seed,kind=kind,epochs=len(log),best_epoch=ep,initial_validation_MAE=initial,neural_fit=model.calib is None,lowdim_fit=model.calib is not None))
                torch.save(dict(state_dict=model.state_dict(),seed=seed,kind=kind),folder/'models'/f'{kind}_{seed}.pt')
                if model.calib is not None:
                    assert all(torch.equal(v,model.core.state_dict()[k]) for k,v in source_state.items())
                    values=model.calib.detach().tolist();parameters.append(dict(direction=direction,seed=seed,kind=kind,values=json.dumps(values),fit_parameters=len(values)))
                    if kind=='power_transport2':
                        jac=[]
                        for i in range(100):
                            pred=model(x['target_train'][i:i+1],current['target_train'][i:i+1]).sum()/truth['target_train'].mean()
                            jac.append(torch.autograd.grad(pred,model.calib)[0].detach())
                        sv=torch.linalg.svdvals(torch.stack(jac).double());rank=int((sv>sv[0]*100*torch.finfo(torch.float32).eps).sum())
                        gains=model.gains().detach();assert torch.isclose(gains[0]+gains[3],gains[1]+gains[2],atol=1e-7)
                        sensitivity.append(dict(direction=direction,seed=seed,rank=rank,singular_max=float(sv[0]),singular_min=float(sv[-1]),condition=float(sv[0]/sv[-1]) if sv[-1]>0 else None,force_scale=float(gains[0].exp()),length_scale=float(gains[3].exp())))
                for g in ['target_validation','target_evaluation']:
                    pred=infer(model,x[g],current[g]).numpy().astype(float);tr=a[g+'_truth'];gm=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                    for regime,mask in [('all',np.ones(len(pred),bool)),('highmotion',change[g].numpy()>motion_threshold)]:
                        ix=np.flatnonzero(mask);metrics.append(dict(direction=direction,seed=seed,kind=kind,group=g,regime=regime,n=len(ix),days=int(gm.day.iloc[ix].nunique()),MAE=float(abs(pred[ix]-tr[ix]).mean()),zero_labels=int((tr[ix]==0).sum())))
                    for i in range(len(pred)):predictions.append(dict(direction=direction,seed=seed,kind=kind,group=g,array_row=i,day=gm.day.iloc[i],truth=float(tr[i]),prediction=float(pred[i]),highmotion=bool(change[g][i]>motion_threshold)))
                print(direction,seed,kind,'elapsed',round(time.perf_counter()-started,1),flush=True)
            for name,rows in [('metrics',metrics),('predictions',predictions),('stages',stages),('parameters',parameters),('sensitivity',sensitivity)]:pd.DataFrame(rows).to_csv(DEST/(name+'.csv'),index=False)
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==ph
    st=pd.DataFrame(stages)
    (DEST/'run_complete.json').write_text(json.dumps(dict(status='completed',new_GRU_fits=int(st.neural_fit.sum()),lowdim_fits=int(st.lowdim_fit.sum()),reused_source_checkpoints=5,protocol_hash=ph),indent=2),encoding='utf-8')
    print(pd.DataFrame(metrics).query('regime == "all"').groupby(['direction','kind','group']).MAE.mean().to_string(),flush=True)


if __name__=='__main__':main()
