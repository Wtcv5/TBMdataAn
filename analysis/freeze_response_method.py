"""Seal the chosen research method and strong comparator without new training."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_response_transfer import ResponseModel
from train_source_relevance import decode

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
DEST=OUT/'response_method_frozen_20261101'


def main():
    torch.set_num_threads(2)
    if (DEST/'freeze_manifest.json').exists():
        raise FileExistsError('Existing sealed manifest must not be overwritten')
    DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True);(DEST/'source').mkdir(exist_ok=True)
    base=OUT/'response_transfer_v1';weighted=OUT/'weighted_response_v1'
    m=pd.read_csv(weighted/'metrics.csv');rows=m[m.model.eq('conditional_weight')&m.stage.eq('target_adapted')&m.split.eq('validation')]
    seed=int(rows.sort_values(['MAE','seed']).iloc[0].seed)
    original=json.loads((base/'replay_model.json').read_text())
    sources={weighted/'models'/f'conditional_weight_target_adapted_{seed}.pt':DEST/'models'/'conditional_response.pt',
             base/original['checkpoint']:DEST/'models'/'uniform_transfer.pt',
             base/'data_config.json':DEST/'data_config.json'}
    for name in ['train_weighted_response.py','train_response_transfer.py','prepare_conditional_source.py','prepare_source_relevance.py','train_source_relevance.py','verify_weighted_response.py']:
        sources[ROOT/name]=DEST/'source'/name
    copied={}
    for source,target in sources.items():
        shutil.copy2(source,target)
        digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest==hashlib.sha256(target.read_bytes()).hexdigest()
        copied[str(target.relative_to(DEST))]=dict(original=str(source.relative_to(ROOT)),sha256=digest)
    raw=dict(np.load(base/'dataset.npz'));cfg=json.loads((DEST/'data_config.json').read_text());replay=[];metrics=[]
    stored=pd.read_csv(weighted/'predictions.csv')
    for name,filename,kind,selected in [('conditional_response','conditional_response.pt','conditional_weight',seed),('uniform_transfer','uniform_transfer.pt','full_source',int(original['seed']))]:
        model=ResponseModel();model.load_state_dict(torch.load(DEST/'models'/filename,weights_only=True)['state_dict']);model.eval()
        for split in ['validation','evaluation']:
            pred=decode(model,raw,cfg,split);truth=raw['target_'+split+'_truth']
            old=stored[stored.model.eq(kind)&stored.stage.eq('target_adapted')&stored.seed.eq(selected)&stored.split.eq(split)].sort_values('array_row')
            assert np.allclose(old.prediction,pred,rtol=1e-6,atol=1e-3)
            metrics.append(dict(model=name,seed=selected,split=split,n=len(pred),MAE=float(abs(pred-truth).mean())))
            for i in range(len(pred)):replay.append(dict(model=name,split=split,array_row=i,truth=float(truth[i]),prediction=float(pred[i])))
    pd.DataFrame(metrics).to_csv(DEST/'selected_checkpoint_metrics.csv',index=False);pd.DataFrame(replay).to_csv(DEST/'selected_checkpoint_predictions.csv',index=False)
    manifest=dict(freeze_date='2026-11-01 Asia/Shanghai',research_method='Full-source conditional-response density-ratio weighted pretraining followed by target adaptation',
        method_status='Architecture and training recipe frozen for confirmatory evaluation; not established superior to uniform transfer',
        selected_seed=seed,selection_rule='Within fixed conditional-weight method, lowest target validation raw-torque MAE; tie lower seed. Evaluation excluded from seed choice.',
        caveat='Method was developed after repeated examination of current evaluation; seed validation selection does not make current evaluation independent.',
        architecture='GRU7->24 plus24->32 GELU->1,3209parameters; four real observations; standardized log torque increment',
        weights='exp(joint-domain logit minus history-domain logit), source mean normalized to1; all5000 source windows retained',
        target_training_labels=100,target_validation_labels=1000,source_training_windows=5000,
        comparator=dict(method='Uniform full-source pretraining and target adaptation',seed=int(original['seed']),role='Strong engineering reference; not displaced by weighted method'),
        stop_structure_search=True,no_prediction_mixing=True,no_test_based_gating=True,
        next_work='Implement unchanged recipe on new predeclared time/device evaluations; source provenance and signal semantics checks; do not relabel existing development split as independent test',
        files=copied,development_dataset_sha256=hashlib.sha256((base/'dataset.npz').read_bytes()).hexdigest(),
        verification=dict(copied_files_sha256_match=True,selected_checkpoints_replayed=2,metric_rows_recomputed=4))
    (DEST/'freeze_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(metrics).to_string(index=False));print('Frozen files',len(copied),'selected seed',seed)


if __name__=='__main__':main()
