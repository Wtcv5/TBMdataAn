"""Frozen-model engineering diagnostics; no tuning, refitting or safety thresholds."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

DEST=Path(__file__).resolve().parent/'outputs/engineering_use_v1'
SOURCE=DEST.parent/'engineering_transfer_v1'
QUANTILES=[.75,.90]


def measure(y,pred,threshold):
    high=y>=threshold;alert=pred>=threshold
    tp=int((high&alert).sum());fp=int((~high&alert).sum());fn=int((high&~alert).sum());tn=int((~high&~alert).sum())
    error=pred-y;k=int(np.ceil(len(y)*.25))
    top_y=set(np.argsort(-y,kind='stable')[:k]);top_p=set(np.argsort(-pred,kind='stable')[:k])
    return dict(n=len(y),actual_high=int(high.sum()),predicted_high=int(alert.sum()),TP=tp,FP=fp,FN=fn,TN=tn,
                precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan,
                MAE=float(abs(error).mean()),signed_bias=float(error.mean()),
                high_MAE=float(abs(error[high]).mean()) if high.any() else np.nan,
                high_signed_bias=float(error[high].mean()) if high.any() else np.nan,
                high_underprediction_fraction=float((error[high]<0).mean()) if high.any() else np.nan,
                top_quarter_k=k,top_quarter_overlap=len(top_y&top_p),top_quarter_recall=len(top_y&top_p)/k)


def main():
    DEST.mkdir(exist_ok=True)
    paths=[SOURCE/'dataset.npz',SOURCE/'query_manifest.csv',SOURCE/'data_config.json',SOURCE/'predictions.csv',SOURCE/'metrics.csv',SOURCE/'replay_model.json']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    raw=dict(np.load(paths[0]));mf=pd.read_csv(paths[1]);cfg=json.loads(paths[2].read_text());p=pd.read_csv(paths[3]);metrics=pd.read_csv(paths[4])
    labels=np.expm1(raw['y']*np.array(cfg['label_log_std'])+np.array(cfg['label_log_mean']))
    train=mf.split.eq('train').to_numpy();thresholds={target:{str(q):float(np.quantile(labels[train,j],q)) for q in QUANTILES} for j,target in enumerate(['F','T'])}
    selections=[]
    for kind,g in metrics[metrics.split.eq('validation')&metrics.target.eq('T')].groupby('model'):
        best=g.sort_values(['MAE','seed']).iloc[0];selections.append(dict(model=kind,seed=int(best.seed),selected_by='validation torque MAE only'))
    assert next(s['seed'] for s in selections if s['model']=='twin_attention')==json.loads(paths[-1].read_text())['seed']
    protocol=dict(input_hashes=hashes,trained_models=0,main_relative_high_quantile=.75,sensitivity_quantile=.90,
                  thresholds=thresholds,selection=selections,
                  main_question='Does the frozen section-mean predictor help identify relatively high operating-load sections, and does it systematically underestimate?',
                  ranking='Overlap between top ceil(n/4) predicted and observed section means; batch retrospective metric, not an online decision rule',
                  limits=['All thresholds derived from108training labels, not rated machine limits or instantaneous peaks',
                          'Already explored developmental replay, no calibrated alarm claim',
                          'Each neural architecture selects one seed by validation torque only; all5seed metrics also retained',
                          'Quantiles and seed choices are not fitted on evaluation errors; no model or threshold is modified by this diagnostic'])
    (DEST/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows=[];cases=[]
    candidates=[(kind,int(seed),split,g) for (kind,seed,split),g in p.groupby(['model','seed','split'])]
    for split in ['validation','evaluation']:
        ix=np.flatnonzero(mf.split.eq(split));g=pd.DataFrame(dict(query_index=ix,bin_id=mf.bin_id.iloc[ix].to_numpy(),F_true=labels[ix,0],T_true=labels[ix,1],F_pred=raw['persistence'][ix,0],T_pred=raw['persistence'][ix,1]))
        candidates.append(('persistence',0,split,g))
    for kind,seed,split,g in candidates:
        g=g.sort_values('query_index');selected=kind=='persistence' or any(s['model']==kind and s['seed']==seed for s in selections)
        for target in ['F','T']:
            y=g[target+'_true'].to_numpy();pred=g[target+'_pred'].to_numpy()
            for q in QUANTILES:
                threshold=thresholds[target][str(q)];result=measure(y,pred,threshold)
                rows.append(dict(model=kind,seed=seed,selected_checkpoint=selected,split=split,target=target,quantile=q,threshold=threshold,**result))
                if q==.75 and selected:
                    for j,r in enumerate(g.itertuples()):cases.append(dict(model=kind,seed=seed,split=split,target=target,query_index=r.query_index,bin_id=r.bin_id,truth=float(y[j]),prediction=float(pred[j]),relative_high_threshold=threshold,actual_high=bool(y[j]>=threshold),predicted_high=bool(pred[j]>=threshold),signed_error=float(pred[j]-y[j])))
    kpi=pd.DataFrame(rows);kpi.to_csv(DEST/'all_seed_kpis.csv',index=False);kpi[kpi.selected_checkpoint].to_csv(DEST/'selected_checkpoint_kpis.csv',index=False)
    pd.DataFrame(cases).to_csv(DEST/'selected_query_diagnostics.csv',index=False)
    coverage=[]
    for split in ['train','validation','evaluation']:
        ix=np.flatnonzero(mf.split.eq(split))
        for j,target in enumerate(['F','T']):
            y=labels[ix,j]
            coverage.append(dict(split=split,target=target,n=len(y),minimum=float(y.min()),maximum=float(y.max()),mean=float(y.mean()),
                                 training_q75=thresholds[target]['0.75'],above_training_q75=int((y>=thresholds[target]['0.75']).sum()),
                                 training_q90=thresholds[target]['0.9'],above_training_q90=int((y>=thresholds[target]['0.9']).sum())))
    pd.DataFrame(coverage).to_csv(DEST/'load_range_coverage.csv',index=False)
    selected_cases=pd.DataFrame(cases)
    bias=selected_cases.groupby(['model','seed','split','target']).agg(n=('signed_error','size'),signed_bias=('signed_error','mean'),
        underpredicted_sections=('signed_error',lambda x:int(x.lt(0).sum())),overpredicted_sections=('signed_error',lambda x:int(x.gt(0).sum())))
    bias.to_csv(DEST/'selected_bias.csv')
    selected=kpi[kpi.selected_checkpoint&kpi.split.eq('evaluation')&kpi.target.eq('T')&kpi['quantile'].eq(.75)]
    assert all(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==h for name,h in hashes.items())
    print('THRESHOLDS',thresholds);print('EVALUATION_T',selected.to_string(index=False),flush=True)


if __name__=='__main__':main()
