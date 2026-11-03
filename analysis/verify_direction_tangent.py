"""Replay every selected checkpoint and verify response-protection geometry."""
import hashlib,json
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector,vector_to_parameters
from train_direction_tangent import DEST,BASE,ResponseModel,representation,reflect,predict


def main():
    torch.set_num_threads(2)
    a=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text())
    met=pd.read_csv(DEST/'metrics.csv');stages=pd.read_csv(DEST/'stages.csv')
    x={g:torch.tensor(representation(a[g+'_x']),dtype=torch.float32) for g in ['target_train','target_validation','target_evaluation']}
    replayed=0;ckpts=set();geometry=[];finite=[]
    for seed in sorted(met.seed.unique()):
        prot=torch.load(DEST/'bases'/f'protection_{seed}.pt',weights_only=True)
        source=ResponseModel();source.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict'])
        anchor=parameters_to_vector(source.parameters()).detach().clone();assert torch.equal(anchor,prot['anchor'])
        q=prot['bases']['direction'];rq=prot['bases']['random'];assert q.shape==rq.shape
        assert q.shape[1]==3209 and (q@q.T-torch.eye(len(q))).abs().max()<5e-6
        assert (rq@rq.T-torch.eye(len(rq))).abs().max()<5e-6
        # Recompute directional derivative independently by finite differences.
        gen=torch.Generator().manual_seed(int(seed)+7000);v=torch.randn(3209,generator=gen);v=v/v.norm();eps=.002
        ids=torch.tensor([0,1,7,20,50,70,99]);small=x['target_train'][ids]
        with torch.no_grad():
            vector_to_parameters(anchor+eps*v,source.parameters());plus=source(small)-source(reflect(small,'direction'))
            vector_to_parameters(anchor-eps*v,source.parameters());minus=source(small)-source(reflect(small,'direction'))
            vector_to_parameters(anchor,source.parameters())
        fd=(plus-minus)/(2*eps);analytic=prot['jacobians']['direction'][ids]@v
        error=float((fd-analytic).abs().max());assert error<.001
        finite.append(dict(seed=int(seed),finite_difference_max_error=error))
        for kind in met[met.seed.eq(seed)].model.unique():
            path=DEST/'models'/f'{kind}_{seed}.pt' if kind!='source_frozen' else DEST/'models'/f'source_{seed}.pt'
            ckpts.add(str(path));state=torch.load(path,weights_only=True)['state_dict'];model=ResponseModel();model.load_state_dict(state)
            assert sum(p.numel() for p in model.parameters())==3209 and all(torch.isfinite(v).all() for v in state.values())
            for group in ['target_validation','target_evaluation']:
                z=predict(model,x[group]).numpy();ld=z*cfg['label_delta_std']+cfg['label_delta_mean'];pred=np.maximum(0,np.expm1(np.clip(a[group+'_current_log_T']+ld,-20,20)))
                row=met[(met.seed==seed)&(met.model==kind)&(met.group==group)].iloc[0]
                assert np.isclose(abs(pred-a[group+'_truth']).mean(),row.MAE,rtol=1e-10,atol=1e-8)
                assert row.zero_labels==int((a[group+'_truth']==0).sum());replayed+=1
            if kind.endswith('_project'):
                key=kind.removesuffix('_project');b=prot['bases'][key]
                delta=parameters_to_vector(model.parameters()).detach()-anchor
                residual=float((b@delta).norm());assert residual<5e-6
                geometry.append(dict(seed=int(seed),model=kind,rank=len(b),protected_displacement_norm=residual))
                epoch=stages[(stages.seed==seed)&stages.model.eq(kind)].best_epoch.iloc[0]
                if epoch==0:assert all(torch.equal(v,state[k]) for k,v in source.state_dict().items())
    assert len(ckpts)==35 and len(stages)==35 and replayed==70
    pd.DataFrame(geometry).to_csv(DEST/'projection_verification.csv',index=False)
    pd.DataFrame(finite).to_csv(DEST/'finite_difference_verification.csv',index=False)
    result=dict(status='passed',checkpoints_checked=len(ckpts),neural_fits=len(stages),metrics_replayed=replayed,
        projector_constraints_checked=len(geometry),finite_difference_checks=len(finite),all3209parameters=True,
        nonlinear_preservation='Measured in response_drift.csv, not asserted as mathematical invariance',
        input_and_protocol_hashes_unchanged=json.loads((DEST/'run_complete.json').read_text())['input_hashes_unchanged'])
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)


if __name__=='__main__':main()
