"""Check latent adaptation, frozen source weights and matched-data controls."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_response_adapter import DEST, SOURCE, SEEDS, KINDS, Adapter, tracking


def main():
    torch.set_num_threads(2);raw=dict(np.load(SOURCE/'dataset.npz'));dc=json.loads((SOURCE/'data_config.json').read_text());cfg=json.loads((DEST/'training_protocol.json').read_text())
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((SOURCE.parent/path).read_bytes()).hexdigest()==digest
    context=dict(np.load(DEST/'context_dataset.npz'));cc=json.loads((DEST/'context_config.json').read_text());mf=pd.read_csv(SOURCE/'manifest.csv',parse_dates=['query_time'])
    train=mf[mf.group.eq('target_train')].set_index('array_row');control=tracking(raw['target_train_x'],dc)
    assert np.allclose(control.mean(0),cc['mean']) and np.allclose(np.maximum(control.std(0),.05),cc['std'])
    for group in ['target_train','target_validation','target_evaluation']:
        current=tracking(raw[group+'_x'],dc);expected=(current-np.array(cc['mean']))/np.array(cc['std'])
        assert np.allclose(expected,context[group+'_context'],atol=2e-6)
        dist=((raw[group+'_x'][:,-1,None,:4]-raw['target_train_x'][None,:,-1,:4])**2).sum(-1)
        if group=='target_train':np.fill_diagonal(dist,np.inf)
        assert np.array_equal(dist.argmin(1),context[group+'_donor'])
        if group!='target_train':assert train.query_time.max()<mf[mf.group.eq(group)].query_time.min()
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv');previous=pd.read_csv(SOURCE/'predictions.csv')
    assert len(runs)==30 and runs.origin.eq('trained').sum()==20
    expected_counts=dict(source_zero_shot=0,full_finetune=3209,head_only=833,generic_adapter=269,tracking_adapter=244,stale_tracking_adapter=244)
    assert all(r.trainable_parameters==expected_counts[r.model] for r in runs.itertuples())
    assert not p.duplicated(['model','seed','split','array_row']).any();checks=0;frozen_checks=0;identity_checks=0;isolation=0
    for kind in KINDS:
        for seed in SEEDS:
            model=Adapter(kind);pre=torch.load(SOURCE/'models'/f'pretrain_full_{seed}.pt',weights_only=True)['state_dict'];model.base.load_state_dict(pre)
            if 'adapter' in kind:
                x=torch.tensor(raw['target_validation_x'][:3]);c=torch.tensor(context['target_validation_context'][:3]);model.eval()
                with torch.no_grad():assert torch.allclose(model(x,c),model.base(x),atol=1e-7)
                identity_checks+=1
            model.load_state_dict(torch.load(DEST/'models'/f'{kind}_{seed}.pt',weights_only=True)['state_dict']);model.eval()
            for key,value in model.base.state_dict().items():
                if kind not in ['head_only','full_finetune'] or (kind=='head_only' and key.startswith('gru.')):
                    assert torch.equal(value,pre[key]);frozen_checks+=1
            for split in ['validation','evaluation']:
                group='target_'+split;x=torch.tensor(raw[group+'_x'],dtype=torch.float32)
                c=torch.tensor(context['target_train_context'][context[group+'_donor']] if kind=='stale_tracking_adapter' else context[group+'_context'],dtype=torch.float32)
                with torch.no_grad():z=np.concatenate([model(x[i:i+512],c[i:i+512]).numpy() for i in range(0,len(x),512)])
                decoded=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*dc['label_delta_std']+dc['label_delta_mean'],-20,20)))
                g=p[p.model.eq(kind)&p.seed.eq(seed)&p.split.eq(split)].sort_values('array_row');assert np.array_equal(g.array_row,np.arange(len(x)))
                assert np.allclose(decoded,g.prediction,rtol=1e-6,atol=1e-3) and np.allclose(g.truth,raw[group+'_truth'])
                if kind=='full_finetune':
                    old=previous[previous.model.eq('transfer_full')&previous.seed.eq(seed)&previous.split.eq(split)].sort_values('array_row');assert np.allclose(old.prediction,g.prediction,rtol=1e-6,atol=1e-3)
                e=g.prediction-g.truth;r=m[m.model.eq(kind)&m.seed.eq(seed)&m.split.eq(split)].iloc[0];base=(g.persistence-g.truth).abs().mean()
                assert len(g)==r.n and np.isclose(abs(e).mean(),r.MAE) and np.isclose(np.sqrt(np.mean(e**2)),r.RMSE) and np.isclose(100*(1-abs(e).mean()/base),r.skill_percent);checks+=1
                if kind in ['source_zero_shot','full_finetune','head_only','generic_adapter']:
                    with torch.no_grad():assert torch.allclose(model(x[:3],c[:3]),model(x[:3],c[:3]+10),atol=1e-7)
                    isolation+=1
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        t=m[m.split.eq(r.split)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-t.tracking_adapter.mean()/t[r.reference].mean()),r.improvement_percent) and int(t.tracking_adapter.lt(t[r.reference]).sum())==r.winning_seeds
    # Reused no-update source is not genuinely zero-label: common scaling used
    # target100labels. Keep that qualification explicit in the verification.
    result=dict(status='passed',metrics_recomputed=checks,all30checkpoints_replayed=True,frozen_parameter_checks=frozen_checks,
                initial_adapter_identity_checks=identity_checks,unused_context_isolation_checks=isolation,
                context_scaling_training_only=True,stale_heldout_contexts_from_training_past=True,input_hashes_unchanged=True,
                target_training_labels=100,target_validation_labels=1000,no_update_source_still_uses_target_scaling=True)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
