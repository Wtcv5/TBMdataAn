"""Probe weak identification beyond Jacobian rank at the prior/selected model."""
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from minimal_twin_dynamics import MinimalTwinDynamics
from train_minimal_twin_dynamics import fit_alpha,SEEDS
from audit_minimal_identification import DEST,BASE


def main():
    torch.set_num_threads(2);a=np.load(DEST/'source_dataset.npz');t=np.load(BASE/'dataset.npz');mf=pd.read_csv(BASE/'query_manifest.csv');cfg=json.loads((BASE/'data_config.json').read_text())
    fit=pd.read_csv(DEST/'parameter_fits.csv');selected=pd.read_csv(DEST/'selected_parameters.csv');tr=np.flatnonzero(mf.group.eq('target_train'))
    x=torch.tensor(t['query_x'][tr],dtype=torch.float64);f=torch.tensor(a['target_features'][tr],dtype=torch.float64);y=torch.tensor(np.log1p(t['query_truth'][tr])-t['query_current_log_T'][tr],dtype=torch.float64);scale=cfg['label_delta_std']
    sensitivity=[];profiles=[]
    for seed in SEEDS:
        model=MinimalTwinDynamics().double();model.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        for p in model.parameters():p.requires_grad_(False)
        row=fit[fit.model.eq('dynamic_two')&fit.seed.eq(seed)&fit.regularization.eq(0)].iloc[0];alpha=torch.tensor([row.alpha_c,row.alpha_d],dtype=torch.float64,requires_grad=True)
        pred=model(x,f,alpha)/scale;j=torch.stack([torch.autograd.grad(pred[i],alpha,retain_graph=True)[0] for i in range(len(x))]);sv=torch.linalg.svdvals(j)
        sensitivity.append(dict(seed=seed,alpha_c=row.alpha_c,alpha_d=row.alpha_d,coupling_norm=float(j[:,0].norm()),damping_norm=float(j[:,1].norm()),singular_min=float(sv[-1]),condition_number=float(sv[0]/sv[-1])))
        for damping in [-40.,-30.,-20.,-10.,-5.,0.,5.]:
            with torch.no_grad():loss=float(F.smooth_l1_loss(model(x,f,torch.tensor([row.alpha_c,damping],dtype=torch.float64))/scale,y/scale))
            profiles.append(dict(seed=seed,alpha_c_fixed=row.alpha_c,alpha_d=damping,training_data_loss=loss))
    pd.DataFrame(sensitivity).to_csv(DEST/'unregularized_sensitivity.csv',index=False);pd.DataFrame(profiles).to_csv(DEST/'training_damping_profiles.csv',index=False)
    chosen=selected[selected.model.eq('dynamic_two')].sort_values(['validation_mae','seed']).iloc[0];seed=int(chosen.seed)
    model=MinimalTwinDynamics().double();model.load_state_dict(torch.load(DEST/'models'/f'source_{seed}.pt',weights_only=True)['state_dict']);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    diagnostics=[];sections=mf.iloc[tr].candidate_bin.to_numpy()
    for section in ['none']+sorted(set(sections))+['stop_zero_windows']:
        keep=np.ones(len(tr),bool)
        if section=='stop_zero_windows':keep=t['query_truth'][tr]!=0
        elif section!='none':keep=sections!=section
        alpha,info=fit_alpha(model,x[keep],f[keep],y[keep],'dynamic_two',0.,scale)
        diagnostics.append(dict(seed=seed,omitted_section=section,n=int(keep.sum()),alpha_c=float(alpha[0]),alpha_d=float(alpha[1]),regularization=0.,**info))
    pd.DataFrame(diagnostics).to_csv(DEST/'unregularized_section_deletions.csv',index=False)
    result=dict(status='completed',diagnostic_seed_selected_by_validation=seed,additional_unregularized_refits=len(diagnostics),
        scope='All5seed unregularized-fit Jacobians; training-only damping profiles; selected-seed section and stop-label deletion. No evaluation-based choice or new forecast model.')
    (DEST/'identifiability_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(pd.DataFrame(sensitivity).to_string(index=False));print(pd.DataFrame(diagnostics)[['omitted_section','n','alpha_c','alpha_d']].to_string(index=False),flush=True)


if __name__=='__main__':main()
