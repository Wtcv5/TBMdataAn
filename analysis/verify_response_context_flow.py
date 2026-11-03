"""Structural checks only; these do not measure forecast skill or originality."""
import json
import numpy as np
import torch
from response_context_flow import ResponseContextFlow
from audit_modern_response_design import BASE, DEST


def main():
    torch.set_num_threads(2);torch.manual_seed(42);a=np.load(BASE/'dataset.npz')
    history=torch.tensor(a['target_validation_x'][:2]);support=torch.tensor(a['target_train_x'][:8])[None].expand(2,-1,-1,-1)
    response=torch.tensor(a['target_train_y'][:8])[None].expand(2,-1);horizon=torch.ones(2,8)/3
    valid=torch.ones(2,8,dtype=torch.bool);mature=torch.arange(8)[None].expand(2,-1).float();start=torch.ones(2)*100
    model=ResponseContextFlow();model.eval();duration=torch.ones(2)*20
    args=[history,support,response,horizon,valid,mature,start,duration]
    pred=model(*args);assert torch.isfinite(pred).all()
    args[-1]=torch.zeros(2);assert torch.equal(model(*args),torch.zeros(2));args[-1]=duration
    order=torch.tensor([4,2,0,7,1,3,5,6]);permuted=[history,support[:,order],response[:,order],horizon[:,order],valid[:,order],mature[:,order],start,duration]
    assert torch.allclose(model(*permuted),pred,atol=1e-6)
    bad=list(args);bad[5]=mature+100
    try:model(*bad)
    except ValueError:pass
    else:raise AssertionError('Future response accepted')
    hidden=torch.randn(2,model.state_dim);ctx=torch.randn(2,model.context_dim);observed=history[:,-1,:6]
    left=model.evolve(hidden,torch.ones(2)*.3,ctx,observed)
    right=model.evolve(model.evolve(hidden,torch.ones(2)*.1,ctx,observed),torch.ones(2)*.2,ctx,observed)
    assert torch.allclose(left,right,rtol=1e-4,atol=1e-5)
    masked=list(args);masked[4]=torch.zeros_like(valid);p0=model(*masked)
    masked[2]=response+100;assert torch.equal(p0,model(*masked))
    changed=list(args);changed[2]=response.flip(1)
    difference=float((model(*changed)-pred).abs().max().detach());assert difference>1e-8
    before={k:v.clone() for k,v in model.state_dict().items()}
    with torch.no_grad():model(*args)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    model.zero_grad();model(*args).sum().backward()
    assert model.operator.weight.grad is not None and torch.isfinite(model.operator.weight.grad).all()
    result=dict(status='passed',forecast_parameters=sum(p.numel() for p in model.parameters()),zero_horizon_identity=True,
        support_order_invariance=True,future_response_rejected=True,masked_response_values_ignored=True,
        fixed_context_flow_composition_within_numerical_tolerance=True,context_response_changes_forecast=difference,
        inference_preserves_parameters=True,operator_gradient_finite=True,training_fits=0,
        interpretation='Untrained numerical prototype only; no forecast accuracy, safe control, causal identification or originality established.')
    DEST.mkdir(exist_ok=True);(DEST/'prototype_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
