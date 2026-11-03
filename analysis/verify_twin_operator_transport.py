"""Real-data structural checks of paired operator transport; no training claims."""
import copy
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from twin_operator_transport import TwinOperatorTransport
from prepare_twin_operator_transport import DEST, OUT, BASE, batch


def must_fail(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid archive/calibration accepted')


def main():
    torch.set_num_threads(2);torch.manual_seed(42);a=dict(np.load(DEST/'dataset.npz'));mf=pd.read_csv(DEST/'query_manifest.csv')
    cfg=json.loads((DEST/'data_protocol.json').read_text())
    for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    raw=np.load(BASE/'dataset.npz');tr=mf[mf.group.eq('target_train')]
    dc=json.loads((DEST/'data_config.json').read_text());old=json.loads((BASE/'data_config.json').read_text())
    train_delta=np.log1p(a['query_truth'][tr.array_row])-a['query_current_log_T'][tr.array_row]
    assert np.isclose(dc['label_delta_mean'],train_delta.mean()) and np.isclose(dc['label_delta_std'],max(train_delta.std(),.05))
    assert len(tr)==23 and np.allclose(a['calibration_y'],a['query_y'][tr.array_row])
    for group,g in mf.groupby('group'):
        expected=(np.log1p(raw[group+'_truth'][g.original_array_row])-raw[group+'_current_log_T'][g.original_array_row]-dc['label_delta_mean'])/dc['label_delta_std']
        assert np.allclose(a['query_y'][g.array_row],expected,atol=1e-6)
        logs_new=a['query_x'][g.array_row,:,:6]*np.array(dc['input_std'])+np.array(dc['input_mean'])
        logs_old=raw[group+'_x'][g.original_array_row,:,:6]*np.array(old['input_std'])+np.array(old['input_mean'])
        assert np.allclose(logs_new,logs_old,atol=3e-6)
        assert np.allclose(a['query_x'][g.array_row,:,6],raw[group+'_x'][g.original_array_row,:,6])
    train_logs=a['calibration_x'][:,:,:6]*np.array(dc['input_std'])+np.array(dc['input_mean'])
    assert np.allclose(dc['input_mean'],train_logs.reshape(-1,6).mean(0),atol=1e-6)
    assert np.allclose(dc['input_std'],np.maximum(train_logs.reshape(-1,6).std(0),.05),atol=1e-6)
    ix=mf.index[mf.group.eq('target_validation')][:2].to_numpy();kwargs,_=batch(a,ix)
    model=TwinOperatorTransport();model.eval();pred,detail=model(**kwargs,return_details=True)
    assert torch.isfinite(pred).all() and torch.allclose(detail['operator'],detail['source_operator'],atol=1e-7)
    assert torch.linalg.eigvalsh((detail['operator']+detail['operator'].transpose(1,2))/2).max()<0
    empty=copy.deepcopy(kwargs);empty['calibration_pairs']['valid'].zero_()
    assert torch.allclose(pred,model(**empty),atol=1e-7)
    kwargs0=copy.deepcopy(kwargs);kwargs0['nominal_horizon_seconds'].zero_();assert torch.equal(model(**kwargs0),torch.zeros(2))
    wrong=copy.deepcopy(kwargs);wrong['source_bank']['bin']+=1;must_fail(lambda:model(**wrong))
    late=copy.deepcopy(kwargs);late['source_bank']['maturity']=late['history_start'][:,None].expand_as(late['source_bank']['maturity']);must_fail(lambda:model(**late))
    late=copy.deepcopy(kwargs);late['calibration_pairs']['maturity']=late['history_start'][:,None].expand_as(late['calibration_pairs']['maturity']);must_fail(lambda:model(**late))
    late=copy.deepcopy(kwargs);late['calibration_pairs']['source']['maturity']=late['calibration_pairs']['start'][:,:,None].expand_as(late['calibration_pairs']['source']['maturity']);must_fail(lambda:model(**late))
    wrong=copy.deepcopy(kwargs);wrong['calibration_pairs']['source']['bin']+=1;must_fail(lambda:model(**wrong))
    # Nonzero diagnostic head values test representational capacity only; these
    # are not learned parameters, a trained checkpoint, or performance evidence.
    with torch.no_grad():
        model.rotation_head.weight.normal_(std=.05);model.rate_head.weight.normal_(std=.05)
    pred,detail=model(**kwargs,return_details=True);q=detail['rotation'];eye=torch.eye(model.state_dim)[None]
    assert torch.allclose(q@q.transpose(1,2),eye.expand_as(q),atol=2e-6)
    assert torch.linalg.eigvalsh((detail['operator']+detail['operator'].transpose(1,2))/2).max()<0
    changed=copy.deepcopy(kwargs);changed['calibration_pairs']['response']=changed['calibration_pairs']['response'].flip(1)
    target_difference=float((pred-model(**changed)).abs().max().detach());assert target_difference>1e-8
    changed=copy.deepcopy(kwargs);changed['source_bank']['response']=changed['source_bank']['response']+.5
    source_difference=float((pred-model(**changed)).abs().max().detach());assert source_difference>1e-8
    empty_pred=model(**empty);empty2=copy.deepcopy(empty);empty2['calibration_pairs']['response']+=100
    assert torch.equal(empty_pred,model(**empty2))
    z=torch.randn(2,model.state_dim);obs=kwargs['history'][:,-1,:6];op=detail['operator']
    direct=model.evolve_operator(z,torch.ones(2)*.3,op,obs)
    composed=model.evolve_operator(model.evolve_operator(z,torch.ones(2)*.1,op,obs),torch.ones(2)*.2,op,obs)
    assert torch.allclose(direct,composed,rtol=1e-4,atol=1e-5)
    before={k:v.clone() for k,v in model.state_dict().items()}
    with torch.no_grad():model(**kwargs)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    model.freeze_source_for_target_identification();model.zero_grad();model(**kwargs).sum().backward()
    for name,p in model.named_parameters():
        if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),name
        else:assert p.grad is None,name
    result=dict(status='passed',parameters=sum(p.numel() for p in model.parameters()),target_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        target_training_labels=23,query_counts=mf.group.value_counts().to_dict(),zero_initial_calibration_preserves_source_operator=True,
        candidate_section_checks=True,source_and_calibration_causality_checks=True,orthogonality=True,negative_symmetric_part=True,
        zero_horizon_identity=True,masked_response_values_ignored=True,source_response_perturbation_effect=source_difference,
        paired_target_response_permutation_effect=target_difference,real_data_label_and_input_alignment=True,input_hashes_unchanged=True,scaling_uses_only23target_training_labels=True,
        no_inference_parameter_mutation=True,finite_calibration_gradients_and_frozen_source=True,new_training_fits=0,
        note='Structural tests use untrained weights and temporary diagnostic perturbations. No accuracy, physical stability, causality identification or originality claim.')
    (DEST/'prototype_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
