"""Verify nested data budgets, reused checkpoints and learning-curve metrics."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from prepare_response_budgets import DEST, BASE, OUT, BUDGETS, FIELDS
from train_response_budgets import KINDS
from train_response_transfer import ResponseModel, SEEDS


def main():
    torch.set_num_threads(2);dc=json.loads((DEST/'data_config.json').read_text());protocol=json.loads((DEST/'training_protocol.json').read_text())
    for cfg in [dc,protocol]:
        for path,digest in cfg['input_hashes'].items():assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==digest
    raw=dict(np.load(DEST/'dataset.npz'));original=dict(np.load(BASE/'dataset.npz'));cfg=json.loads((BASE/'data_config.json').read_text());mf=pd.read_csv(DEST/'training_manifest.csv',parse_dates=['query_time','history_start','label_time'])
    for b in BUDGETS:
        g=mf[mf.budget.eq(b)].sort_values('array_row');assert len(g)==b and g.query_time.dt.floor('D').nunique()==57
        assert (g.history_start.iloc[1:].to_numpy()>g.label_time.iloc[:-1].to_numpy()).all()
    assert set(mf[mf.budget.eq(100)].query_row)<=set(mf[mf.budget.eq(500)].query_row)<=set(mf[mf.budget.eq(1000)].query_row)
    assert np.allclose(raw['x_100'],original['target_train_x'],atol=2e-6) and np.allclose(raw['y_100'],original['target_train_y'],atol=2e-6)
    for key in raw:
        if key.startswith('target_'):assert np.array_equal(raw[key],original[key])
    d=pd.read_parquet(OUT/'response_knowledge_v1/TBM9_commands.parquet');t=d.time.to_numpy(dtype='datetime64[ns]');values=d[FIELDS].to_numpy(float)
    for b in BUDGETS:
        g=mf[mf.budget.eq(b)].sort_values('array_row');q=g.query_row.to_numpy();lab=g.label_row.to_numpy();h=q[:,None]+np.arange(-3,1)
        assert d.command_candidate.to_numpy()[h].all() and d.core_valid.iloc[lab].all()
        assert np.all(d.source_id.to_numpy()[h]==g.source_id.to_numpy()[:,None])
        assert np.allclose((np.log1p(values[h])-np.array(cfg['input_mean']))/np.array(cfg['input_std']),raw[f'x_{b}'][:,:,:6],atol=3e-6)
        current=np.log1p(d['T'].iloc[q].to_numpy());y=(np.log1p(d['T'].iloc[lab].to_numpy())-current-cfg['label_delta_mean'])/cfg['label_delta_std']
        assert np.allclose(y,raw[f'y_{b}'],atol=4e-6)
        horizon=(t[lab]-t[q])/np.timedelta64(1,'s');assert np.all((horizon>=20)&(horizon<=25))
        assert g.label_time.max()<pd.to_datetime(json.loads((OUT/'engineering_transfer_v1/data_config.json').read_text())['validation_start'])
    p=pd.read_csv(DEST/'predictions.csv');m=pd.read_csv(DEST/'metrics.csv');runs=pd.read_csv(DEST/'runs.csv')
    assert len(runs)==60 and runs.origin.eq('trained').sum()==30
    old=pd.read_csv(BASE/'metrics.csv');ad=pd.read_csv(OUT/'response_adapter_v1/metrics.csv');metric_checks=0;frozen=0
    assert not p.duplicated(['budget','model','seed','split','array_row']).any()
    for r in runs.itertuples():
        model=ResponseModel();model.load_state_dict(torch.load(DEST/'models'/f'{r.model}_{r.budget}_{r.seed}.pt',weights_only=True)['state_dict']);model.eval()
        if r.model in ['head_only','source_no_update']:
            source=torch.load(BASE/'models'/f'pretrain_full_{r.seed}.pt',weights_only=True)['state_dict']
            for key,value in model.state_dict().items():
                if r.model=='source_no_update' or key.startswith('gru.'):assert torch.equal(value,source[key]);frozen+=1
        for split in ['validation','evaluation']:
            group='target_'+split;x=torch.tensor(raw[group+'_x'],dtype=torch.float32)
            with torch.no_grad():z=np.concatenate([model(x[j:j+512]).numpy() for j in range(0,len(x),512)])
            pred=np.maximum(0,np.expm1(np.clip(raw[group+'_current_log_T']+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))
            g=p[p.budget.eq(r.budget)&p.model.eq(r.model)&p.seed.eq(r.seed)&p.split.eq(split)].sort_values('array_row');assert np.array_equal(g.array_row,np.arange(len(x)))
            assert np.allclose(g.prediction,pred,rtol=1e-6,atol=1e-3) and np.allclose(g.truth,raw[group+'_truth'])
            e=g.prediction-g.truth;line=m[m.budget.eq(r.budget)&m.model.eq(r.model)&m.seed.eq(r.seed)&m.split.eq(split)].iloc[0]
            assert line.n==len(x) and np.isclose(e.abs().mean(),line.MAE) and np.isclose(np.sqrt(np.mean(e**2)),line.RMSE) and np.isclose(100*(1-e.abs().mean()/(g.persistence-g.truth).abs().mean()),line.skill_percent);metric_checks+=1
            if r.budget==100:
                if r.model in ['target_only','full_finetune']:
                    name='target_only_full' if r.model=='target_only' else 'transfer_full';prior=old[old.model.eq(name)&old.seed.eq(r.seed)&old.split.eq(split)].iloc[0]
                else:
                    name='head_only' if r.model=='head_only' else 'source_zero_shot';prior=ad[ad.model.eq(name)&ad.seed.eq(r.seed)&ad.split.eq(split)].iloc[0]
                assert np.isclose(prior.MAE,line.MAE,rtol=1e-6)
    for r in pd.read_csv(DEST/'comparisons.csv').itertuples():
        tab=m[m.budget.eq(r.budget)&m.split.eq(r.split)].pivot(index='seed',columns='model',values='MAE')
        assert np.isclose(100*(1-tab[r.model].mean()/tab[r.reference].mean()),r.improvement_percent) and tab[r.model].lt(tab[r.reference]).sum()==r.winning_seeds
    for r in pd.read_csv(DEST/'validation_selected_models.csv').itertuples():
        best=m[m.budget.eq(r.budget)&m.split.eq('validation')].sort_values(['MAE','model','seed']).iloc[0]
        assert best.model==r.model and best.seed==r.seed and np.isclose(best.MAE,r.validation_MAE)
        selected=m[m.budget.eq(r.budget)&m.model.eq(r.model)&m.seed.eq(r.seed)&m.split.eq('evaluation')].iloc[0]
        assert np.isclose(selected.MAE,r.evaluation_MAE)
    dates=pd.read_csv(BASE/'manifest.csv');monthly_checks=0
    grouped={key:g.set_index('array_row') for key,g in p.groupby(['budget','model','seed','split'])}
    for r in pd.read_csv(DEST/'monthly_metrics.csv').itertuples():
        meta=dates[dates.group.eq('target_'+r.split)]
        ix=meta[meta.query_time.str.startswith(r.month)].array_row.to_numpy();g=grouped[(r.budget,r.model,r.seed,r.split)].loc[ix]
        assert len(g)==r.n and np.isclose((g.prediction-g.truth).abs().mean(),r.MAE);monthly_checks+=1
    result=dict(status='passed',nested_budgets_verified=BUDGETS,heldout_windows_identical=True,common100sample_scaling=True,
        metric_rows_recomputed=metric_checks,all60checkpoint_evaluations_replayed=True,budget100_reuse_matches=True,
        frozen_parameter_checks=frozen,monthly_metrics_recomputed=monthly_checks,validation_only_model_selection=True,input_hashes_unchanged=True)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
