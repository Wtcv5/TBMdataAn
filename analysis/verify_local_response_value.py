"""Independent replay of operating matching and conditional information probes."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_response_transfer import ResponseModel,SEEDS
from prepare_local_response_value import DEST,BASE,OUT,operating_features
from probe_local_response_value import convert,source_delta,source_statistics,decode


def main():
    torch.set_num_threads(2);a=dict(np.load(DEST/'matching.npz'));t=dict(np.load(BASE/'dataset.npz'));match=pd.read_csv(DEST/'matching_manifest.csv');mf=pd.read_csv(BASE/'query_manifest.csv')
    protocol=json.loads((DEST/'matching_protocol.json').read_text());probe=json.loads((DEST/'probe_protocol.json').read_text())
    for config in [protocol,probe]:
        for path,digest in config['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    assert np.allclose(a['query_operating'],operating_features(t['query_x'])) and np.allclose(a['pool_operating'],operating_features(a['pool_x']))
    assert np.array_equal(np.sort(a['permutation']),np.arange(len(a['permutation'])))
    assert np.array_equal(a['pool_bin'][a['permutation']],a['pool_bin'])
    assert np.allclose(a['pool_horizon'][a['permutation']],a['pool_horizon'])
    spans=np.round(-a['pool_x'][:,0,6]*60).astype(int);assert np.array_equal(spans[a['permutation']],spans)
    caliper=protocol['caliper'];strict=match.status.eq('strict_overlap').to_numpy();checked_pairs=0
    for i,row in match.iterrows():
        mask=a['mask'][i]
        if not mask.any():continue
        cx=a['correct'][i,mask];wx=a['wrong'][i,mask];gx=a['global_match'][i,mask]
        assert 1<=len(cx)<=4 and len(set(wx))==len(cx)
        assert np.all(a['pool_bin'][cx]==t['query_bin'][i]) and np.all(a['pool_bin'][wx]!=t['query_bin'][i])
        for ix in [cx,wx,gx]:
            assert np.all(a['pool_maturity'][ix]<t['query_start'][i])
            assert np.all(spans[ix]==round(-t['query_x'][i,0,6]*60))
        cdist=np.sqrt(np.mean(((a['pool_operating'][cx]-a['query_operating'][i])/a['matching_scale'])**2,1))
        wdist=np.sqrt(np.mean(((a['pool_operating'][wx]-a['query_operating'][i])/a['matching_scale'])**2,1))
        adist=np.sqrt(np.mean(((a['pool_operating'][cx]-a['pool_operating'][wx])/a['matching_scale'])**2,1))
        assert np.isclose(cdist.mean(),row.correct_to_query_mean) and np.isclose(wdist.mean(),row.wrong_to_query_mean) and np.isclose(adist.max(),row.source_pair_match_max)
        assert strict[i]==(max(cdist.max(),wdist.max(),adist.max())<=caliper)
        checked_pairs+=len(cx)
    anchors=pd.read_csv(DEST/'caliper_training_anchors.csv')
    assert len(anchors)==800 and np.isclose(np.quantile(anchors.distance,.95),caliper)
    source=np.load(OUT/'minimal_twin_dynamics_v1/source_dataset.npz');fit=operating_features(source['source_train_x']);assert np.allclose(a['matching_scale'],np.maximum(fit.std(0),.05))
    original=pd.read_csv(OUT/'response_transfer_v1/manifest.csv');rows=original[original.group.eq('source_train')].sort_values('array_row').query_row.to_numpy()
    positions=pd.read_parquet(OUT/'response_knowledge_v1/TBM10_commands.parquet',columns=['position_candidate']).position_candidate.to_numpy();bins=np.floor(positions[rows]/5);span_fit=np.round(-source['source_train_x'][:,0,6]*60).astype(int)
    for r in anchors.itertuples():
        allowed=np.flatnonzero((bins!=bins[r.anchor])&(span_fit==span_fit[r.anchor]));distance=np.sqrt(np.mean(((fit[allowed]-fit[r.anchor])/a['matching_scale'])**2,1))
        assert np.isclose(distance.min(),r.distance) and r.donor in allowed
    old=json.loads((OUT/'response_transfer_v1/data_config.json').read_text());new=json.loads((BASE/'data_config.json').read_text());features=np.load(DEST/'probe_features.npz')
    target=np.log1p(t['query_truth'])-t['query_current_log_T'];history=t['query_x'].reshape(len(mf),-1)
    ix={split:np.flatnonzero(strict&mf.group.eq('target_'+split).to_numpy()) for split in ['train','validation','evaluation']}
    predictions=pd.read_csv(DEST/'predictions.csv');metrics=pd.read_csv(DEST/'metrics.csv');selected=pd.read_csv(DEST/'selected_models.csv');fits=pd.read_csv(DEST/'ridge_fits.csv')
    assert len(metrics)==90 and len(selected)==40 and len(fits)==160 and not predictions.duplicated(['model','seed','split','array_row']).any();checks=0
    truth_source=a['pool_response']*new['label_delta_std']+new['label_delta_mean']
    for seed in SEEDS:
        model=ResponseModel();model.load_state_dict(torch.load(OUT/'response_transfer_v1/models'/f'pretrain_full_{seed}.pt',weights_only=True)['state_dict']);model.eval()
        global_pred=source_delta(model,convert(t['query_x'],new,old),old);pool_pred=source_delta(model,convert(a['pool_x'],new,old),old)
        assert np.allclose(global_pred,features[f'global_source_delta_{seed}']) and np.allclose(pool_pred,features[f'pool_source_delta_{seed}'])
        residual=truth_source-pool_pred;permuted=truth_source[a['permutation']]-pool_pred
        cs,cd=source_statistics(a['pool_x'],a['correct'],a['mask'],residual);ws,wd=source_statistics(a['pool_x'],a['wrong'],a['mask'],residual);gs,gd=source_statistics(a['pool_x'],a['global_match'],a['mask'],residual)
        _,pdyn=source_statistics(a['pool_x'],a['correct'],a['mask'],residual,permuted)
        g=np.c_[history,global_pred];expected=dict(target_history=history,global_response=g,correct_static=np.c_[g,cs],correct_dynamic=np.c_[g,cs,cd],matched_wrong_dynamic=np.c_[g,ws,wd],
            correct_static_wrong_response=np.c_[g,cs,wd],correct_permuted_response=np.c_[g,cs,pdyn],global_matched_dynamic=np.c_[g,gs,gd])
        for name,feat in expected.items():
            assert np.allclose(feat,features[f'{name}_{seed}'])
            c=torch.load(DEST/'models'/f'{name}_{seed}.pt',weights_only=True);mean=c['mean'].numpy();std=c['std'].numpy();weight=c['weight'].numpy();intercept=float(c['intercept'])
            assert np.allclose(mean,feat[ix['train']].mean(0)) and np.allclose(std,np.maximum(feat[ix['train']].std(0),.05)) and np.isclose(intercept,target[ix['train']].mean())
            r=selected[selected.model.eq(name)&selected.seed.eq(seed)].iloc[0];z=torch.tensor((feat[ix['train']]-mean)/std,dtype=torch.float64);y=torch.tensor(target[ix['train']]-intercept,dtype=torch.float64)
            assert torch.allclose((z.T@z+r.regularization*torch.eye(z.shape[1],dtype=torch.float64))@c['weight'],z.T@y,atol=1e-6)
            val_candidates=[]
            for reg in probe['lambda_grid']:
                candidate=torch.linalg.solve(z.T@z+reg*torch.eye(z.shape[1],dtype=torch.float64),z.T@y).numpy()
                pred=decode(((feat[ix['validation']]-mean)/std)@candidate+intercept,t['query_current_log_T'][ix['validation']]);mae=abs(pred-t['query_truth'][ix['validation']]).mean();val_candidates.append(mae)
                f=fits[fits.model.eq(name)&fits.seed.eq(seed)&fits.regularization.eq(reg)].iloc[0];assert np.isclose(f.validation_mae,mae)
            assert np.isclose(r.validation_mae,min(val_candidates))
            for split in ['validation','evaluation']:
                pred=decode(((feat[ix[split]]-mean)/std)@weight+intercept,t['query_current_log_T'][ix[split]])
                q=predictions[predictions.model.eq(name)&predictions.seed.eq(seed)&predictions.split.eq(split)].sort_values('array_row');assert np.array_equal(q.array_row,ix[split]) and np.allclose(q.prediction,pred)
                e=pred-t['query_truth'][ix[split]];r=metrics[metrics.model.eq(name)&metrics.seed.eq(seed)&metrics.split.eq(split)].iloc[0]
                assert np.isclose(r.MAE,abs(e).mean()) and np.isclose(r.RMSE,np.sqrt((e*e).mean())) and r.n==len(e);checks+=1
        for split in ['validation','evaluation']:
            pred=np.expm1(t['query_current_log_T'][ix[split]]);e=pred-t['query_truth'][ix[split]];r=metrics[metrics.model.eq('persistence')&metrics.seed.eq(seed)&metrics.split.eq(split)].iloc[0];assert np.isclose(abs(e).mean(),r.MAE);checks+=1
    result=dict(status='passed',matching_pairs_checked=checked_pairs,source_training_caliper_anchors=800,source_checkpoints_replayed=5,ridge_models_checked=40,ridge_candidates_recomputed=160,
        metrics_recomputed=checks,causal_archive_times=True,same_pair_budget=True,exact_history_span_matching=True,response_permutation_respects_section_and_times=True,
        validation_only_selection=True,input_hashes_unchanged=True,neural_fits=0,
        caveat='Evidence concerns these fixed conditional probes and protocol-defined overlap only. Residual confounding, candidate alignment and limited section coverage remain.')
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
