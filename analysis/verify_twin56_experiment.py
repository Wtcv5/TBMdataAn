"""Independent reconstruction, head-intervention and prediction replay."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from twin56_experiment import (DEST,CAP,DIRECTIONS,SEEDS,BUDGETS,GROUPS,KINDS,
    TARGETS,FROZEN,Predictor,core_hash,sha,write)
from train_response_transfer import seed_all

REGIME_LABELS={0:'R1',1:'R3',2:'R2',3:'R4'}


def decode(z,current,cfg):
    raw=current+np.asarray(z)*cfg['label_delta_std']+cfg['label_delta_mean']
    return np.expm1(np.clip(raw,-20,20)).clip(min=0)


def replay(model,a,g,cfg,random=False):
    model.eval();x=a[g+'_x'];r=a[g+('_random' if random else '_regime')]
    with torch.no_grad():
        z=np.concatenate([model(torch.tensor(x[j:j+256],dtype=torch.float32),torch.tensor(r[j:j+256],dtype=torch.long)).numpy() for j in range(0,len(x),256)])
    return decode(z,a[g+'_current_log_T'],cfg)


def statistical(pack,a,g,cfg):
    xx=a[g+'_x'].reshape(len(a[g+'_x']),20)
    if pack['name']=='Ridge':z=pack['estimator'].predict(xx)
    else:z=next(z for k,z in enumerate(pack['estimator'].staged_predict(xx),1) if k==pack['selected_iteration'])
    return decode(z,a[g+'_current_log_T'],cfg)


def verify_data(direction,a,cfg,mf):
    checks=[];raw={m:pd.read_parquet(CAP/f'{m}_capacity.parquet') for m in direction.split('_to_')}
    sx=a['source_train_x'][:,:,:4].astype(float)
    iqr=np.quantile(sx.reshape(-1,4),.75,axis=0)-np.quantile(sx.reshape(-1,4),.25,axis=0)
    scale=np.where(iqr>1e-8,iqr,1.)
    def score(x):
        delta=abs(x[:,-1,:4]-x[:,:3,:4].mean(1))/scale
        return np.c_[np.maximum(delta[:,0],delta[:,2]),delta[:,1]]
    threshold=np.quantile(score(sx),.75,axis=0)
    gc=json.loads((DEST/direction/'group_config.json').read_text(encoding='utf-8'))
    assert np.array_equal(threshold,np.array(gc['thresholds'])) and np.allclose(iqr,gc['source_IQR'])
    for g in GROUPS:
        m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True);d=raw[m.machine.iloc[0]]
        q=m.query_row.to_numpy(int);lab=m.label_row.to_numpy(int);h=q[:,None]+np.arange(-3,1)[None,:]
        v=d[['F','T','n','v']].to_numpy(float);t=d.time.to_numpy(dtype='datetime64[ns]')
        expected=(np.log1p(v[h])-np.asarray(cfg['input_mean']))/np.asarray(cfg['input_std'])
        assert np.allclose(expected,a[g+'_x'][:,:,:4],atol=3e-5,rtol=1e-5)
        assert np.allclose((t[h]-t[q,None])/np.timedelta64(1,'m'),a[g+'_x'][:,:,4],atol=1e-6)
        assert np.array_equal(v[lab,1],a[g+'_truth'])
        assert np.allclose(np.log1p(v[q,1]),a[g+'_current_log_T'],atol=1e-7)
        assert d.valid_core.to_numpy()[h].all() and d.active.to_numpy()[q].all()
        assert np.array_equal(np.searchsorted(t,t[q]+np.timedelta64(20,'s')),lab)
        assert ((t[lab]-t[q])/np.timedelta64(1,'s')<=25).all()
        invalid=np.r_[0,np.cumsum(~d.valid_core.to_numpy())];assert (invalid[lab+1]-invalid[q]==0).all()
        assert (t[q[1:]-3]>t[lab[:-1]]).all()
        assert np.array_equal(pd.to_datetime(m.history_start).to_numpy(),t[q-3])
        assert np.array_equal(pd.to_datetime(m.query_time).to_numpy(),t[q])
        assert np.array_equal(pd.to_datetime(m.label_time).to_numpy(),t[lab])
        assert np.array_equal(m.source_id.to_numpy(),d.source_id.to_numpy()[q])
        assert np.array_equal(m.day.to_numpy(),pd.to_datetime(t[q]).strftime('%Y-%m-%d').to_numpy())
        assert (d.source_id.to_numpy()[h]==d.source_id.to_numpy()[q,None]).all()
        assert (d.source_id.to_numpy()[q]==d.source_id.to_numpy()[lab]).all()
        sc=score(a[g+'_x'].astype(float));r=2*(sc[:,0]>threshold[0]).astype(int)+(sc[:,1]>threshold[1]).astype(int)
        assert np.array_equal(r,a[g+'_regime'])
        assert np.array_equal(np.sort(r),np.sort(a[g+'_random']))
        decoded=decode(a[g+'_y'],a[g+'_current_log_T'],cfg)
        assert np.allclose(decoded,a[g+'_truth'],atol=.05,rtol=1e-5)
        checks.append(dict(direction=direction,group=g,n=len(q),zeros=int((v[lab,1]==0).sum()),passed=True))
    train=mf[mf.group.eq('target_train_100')].sort_values('array_row');d=raw[train.machine.iloc[0]]
    q=train.query_row.to_numpy(int);h=q[:,None]+np.arange(-3,1)[None,:];tx=np.log1p(d[['F','T','n','v']].to_numpy(float)[h]).astype(np.float32).reshape(-1,4)
    assert np.allclose(tx.mean(0),cfg['input_mean'],atol=2e-5)
    assert np.allclose(np.maximum(tx.std(0),.05),cfg['input_std'],atol=2e-5)
    y=(np.log1p(a['target_train_100_truth'])-a['target_train_100_current_log_T']).astype(np.float32)
    assert np.isclose(y.mean(),cfg['label_delta_mean'],atol=1e-7) and np.isclose(max(y.std(),.05),cfg['label_delta_std'],atol=1e-7)
    assert cfg['target_loss_scale']==max(float(a['target_train_100_truth'].mean()),1)
    parent=mf[mf.group.eq('target_train_1000')].sort_values('array_row');parent_index=parent.query_row.to_numpy()
    random_map=dict(zip(parent_index,a['target_train_1000_random']));previous=set()
    for n in BUDGETS:
        g=f'target_train_{n}';query=mf[mf.group.eq(g)].sort_values('array_row').query_row.to_numpy()
        assert previous.issubset(set(query));previous=set(query)
        assert np.array_equal(a[g+'_random'],np.array([random_map[x] for x in query]))
    for roles in [['source_train','source_validation'],['target_train_1000','target_validation','target_evaluation']]:
        m=mf[mf.group.isin(roles)].sort_values('history_start')
        assert (pd.to_datetime(m.history_start).iloc[1:].to_numpy()>pd.to_datetime(m.label_time).iloc[:-1].to_numpy()).all()
    assert pd.to_datetime(mf[mf.group.eq('source_validation')].label_time).max()<pd.to_datetime(mf[mf.group.eq('target_validation')].history_start).min()
    return checks


def check_log(ck,path):
    log=pd.read_csv(path)
    assert ck['epochs']==len(log)
    initial=float('inf') if ck['stage']=='source' else ck['initial_objective']
    selected=initial if ck['best_epoch']==0 else log.iloc[ck['best_epoch']-1].validation_objective
    assert np.isclose(selected,ck['selected_objective'],atol=1e-6)
    assert selected<=min(initial,log.validation_objective.min())+1e-6
    return selected


def metrics(p):
    rows=[]
    for label in ['all','R1','R2','R3','R4','future_zero']:
        q=p if label=='all' else p[p.truth.eq(0)] if label=='future_zero' else p[p.regime.map(REGIME_LABELS).eq(label)]
        y=q.truth.to_numpy();e=q.prediction.to_numpy()-y;base=abs(q.persistence.to_numpy()-y)
        rows.append(dict(regime=label,n=len(q),days=q.day.nunique(),MAE=float(abs(e).mean()) if len(q) else np.nan,
            RMSE=float(np.sqrt(np.mean(e**2))) if len(q) else np.nan,
            R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)) if len(y)>1 and np.var(y)>0 else np.nan,
            persistence_skill=float(100*(1-abs(e).mean()/base.mean())) if len(q) and base.mean()>0 else np.nan))
    return rows


def main():
    assert (DEST/'run_complete.json').exists()
    prep=json.loads((DEST/'preparation.json').read_text(encoding='utf-8'))
    assert sha(DEST/'protocol.json')==prep['protocol_hash'] and all(sha(p)==h for p,h in prep['input_hashes'].items())
    source_count=0;target_count=0;stat_count=0;artifact_count=0;unique_prediction_rows=0
    data_checks=[];head_checks=[];output=[];metric_rows=[];month_rows=[];artifact_hashes={}
    for direction in DIRECTIONS:
        folder=DEST/direction;a=dict(np.load(folder/'dataset.npz'));cfg=json.loads((folder/'data_config.json').read_text(encoding='utf-8'))
        mf=pd.read_csv(folder/'manifest.csv');data_checks+=verify_data(direction,a,cfg,mf)
        source_models={};prediction_frames={}
        for seed in SEEDS:
            for kind in KINDS:
                key=f'source_{kind}_{seed}';path=folder/'models'/f'{key}.pt';ck=torch.load(path,weights_only=True)
                model=Predictor(kind);model.load_state_dict(ck['state_dict']);model.eval()
                selected=check_log(ck,folder/'logs'/f'{key}.csv')
                r=a['source_validation_random' if kind=='random' else 'source_validation_regime']
                with torch.no_grad():
                    z=model(torch.tensor(a['source_validation_x']),torch.tensor(r,dtype=torch.long))
                    val=float(torch.nn.functional.smooth_l1_loss(z,torch.tensor(a['source_validation_y'],dtype=torch.float32)))
                assert np.isclose(val,selected,atol=1e-6)
                source_models[(kind,seed)]=(model,ck,path);source_count+=1;artifact_hashes[str(path)]=sha(path)
            for budget in BUDGETS:
                source=source_models[('regime',seed)][1]['state_dict'];source_path=source_models[('regime',seed)][2]
                for model_id in ['R1','R_reset','R_perm']:
                    key=f'{model_id}_b{budget}_{seed}';p=folder/'pre_adaptation'/f'{key}.pt';before=torch.load(p,weights_only=True)
                    state=before['state_dict'];assert before['source_checkpoint_sha256']==sha(source_path)
                    assert core_hash(source)==core_hash(state)==before['pre_core_sha256']
                    for name,v in source.items():
                        if not name.startswith('correction.'):assert torch.equal(v,state[name])
                    for name in ['correction.weight','correction.bias']:
                        expected=source[name] if model_id=='R1' else torch.zeros_like(source[name]) if model_id=='R_reset' else source[name][[1,2,3,0]]
                        assert torch.equal(state[name],expected)
                    head_checks.append(dict(direction=direction,budget=budget,seed=seed,model=model_id,source_sha256=sha(source_path),core_sha256=core_hash(state),head_weight_norm=float(state['correction.weight'].norm()),head_bias_norm=float(state['correction.bias'].norm()),passed=True))
                    artifact_hashes[str(p)]=sha(p)
        for path in sorted((folder/'predictions').glob('*.csv')):
            key=path.stem;p=pd.read_csv(path,float_precision='round_trip');artifact_count+=1;unique_prediction_rows+=len(p);artifact_hashes[str(path)]=sha(path)
            assert len(p)==4000 and not p.duplicated(['group','array_row']).any()
            is_stat=key.startswith(('Ridge_','HistGB_'))
            if key=='P':model_id='P';seed=-1;budgets=BUDGETS;model=None
            elif is_stat:
                name,stage,b=key.split('_');budget=int(b[1:]);model_id=name+'_'+stage;seed=-1;budgets=BUDGETS if stage=='source' else [budget]
                cp=folder/'models'/f'{key}.joblib';pack=joblib.load(cp);stat_count+=1;artifact_hashes[str(cp)]=sha(cp)
                verify_statistical(pack,a,cfg,folder/'logs'/f'{key}.csv')
            elif '_b' not in key:
                model_id,s=key.rsplit('_',1);seed=int(s);budgets=BUDGETS;model=source_models[(FROZEN[model_id],seed)][0]
            else:
                base,s=key.rsplit('_',1);model_id,b=base.rsplit('_b',1);seed=int(s);budget=int(b);budgets=[budget]
                cp=folder/'models'/f'{key}.pt';ck=torch.load(cp,weights_only=True);model=Predictor(TARGETS[model_id]);model.load_state_dict(ck['state_dict'])
                selected=check_log(ck,folder/'logs'/f'{key}.csv')
                val=replay(model,a,'target_validation',cfg,model.kind=='random')
                assert np.isclose(abs(val-a['target_validation_truth']).mean(),selected,atol=.03)
                target_count+=1;artifact_hashes[str(cp)]=sha(cp)
            decorated=[]
            for g in ['target_validation','target_evaluation']:
                q=p[p.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                assert np.array_equal(q.array_row.to_numpy(),np.arange(len(q))) and np.array_equal(q.truth.to_numpy(),a[g+'_truth'])
                if key=='P':expected=np.expm1(a[g+'_current_log_T'])
                elif is_stat:expected=statistical(pack,a,g,cfg)
                else:expected=replay(model,a,g,cfg,model.kind=='random')
                assert np.allclose(q.prediction,expected,atol=.02,rtol=2e-5)
                assert np.isfinite(q.prediction).all() and q.prediction.ge(0).all()
                assert np.allclose(q.persistence,np.expm1(a[g+'_current_log_T']),atol=1e-8)
                q['day']=m.day.to_numpy();q['regime']=a[g+'_regime'];q['query_time']=m.query_time.to_numpy()
                q['direction']=direction;q['model']=model_id;q['seed']=seed
                for budget in budgets:
                    z=q.copy();z['budget']=budget;decorated.append(z)
                    for row in metrics(z):metric_rows.append(dict(direction=direction,budget=budget,model=model_id,seed=seed,group=g,**row))
                    for month,part in z.groupby(pd.to_datetime(z.day).dt.strftime('%Y-%m')):
                        month_rows.append(dict(direction=direction,budget=budget,model=model_id,seed=seed,group=g,month=month,n=len(part),MAE=float(abs(part.prediction-part.truth).mean())))
            output.extend(decorated);prediction_frames[key]=p
            print('REPLAY',direction,key,flush=True)
    assert (source_count,target_count,stat_count,artifact_count,unique_prediction_rows)==(60,330,28,390,1560000)
    ledger=pd.read_csv(DEST/'fit_ledger.csv');assert int(ledger.neural_fit.sum())==390 and int(ledger.statistical_fit.sum())==28
    met=pd.DataFrame(metric_rows);met.to_csv(DEST/'metrics.csv',index=False)
    assert len(met)==5544
    summary=met.groupby(['direction','budget','model','group','regime'],as_index=False).agg(n=('n','first'),runs=('seed','nunique'),MAE=('MAE','mean'),MAE_seed_std=('MAE','std'),RMSE=('RMSE','mean'),R2=('R2','mean'),persistence_skill=('persistence_skill','mean'))
    summary.to_csv(DEST/'summary.csv',index=False)
    pd.DataFrame(month_rows).to_csv(DEST/'monthly_metrics.csv',index=False)
    pd.DataFrame(month_rows).groupby(['direction','budget','model','group','month'],as_index=False).agg(n=('n','first'),MAE=('MAE','mean')).to_csv(DEST/'monthly_summary.csv',index=False)
    pd.DataFrame(head_checks).to_csv(DEST/'head_intervention_checks.csv',index=False);pd.DataFrame(data_checks).to_csv(DEST/'data_reconstruction_checks.csv',index=False)
    predictions=pd.concat(output,ignore_index=True);assert len(predictions)==1848000
    comparisons,factorial,selections,decisions=summarize(predictions,summary)
    selections=augment_validation_selection(met,selections)
    selection_diagnostics=save_adaptation_selection()
    selected_artifact_checks=verify_selected_artifacts(selections)
    comparisons.to_csv(DEST/'comparisons.csv',index=False);factorial.to_csv(DEST/'factorial_interaction.csv',index=False)
    write(DEST/'validation_selection.json',selections);write(DEST/'decision.json',decisions)
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    write(DEST/'verification.json',dict(status='passed',source_fits=source_count,target_fits=target_count,statistical_fits=stat_count,
        prediction_artifacts=artifact_count,unique_prediction_rows=unique_prediction_rows,budget_expanded_rows=len(predictions),metric_rows=len(met),
        data_lineage_reconstructed=True,nested_budget_assignments=True,head_interventions_checked=len(head_checks),
        epoch_zero_state_equality_checks=int(selection_diagnostics.epoch_zero_selected.sum()),validation_selected_single_predictors_checked=selected_artifact_checks,
        source_and_target_early_stopping_checked=True,historical_neural_total=1041,new_neural_fits=390,
        independent_test=False,protocol_hash=prep['protocol_hash'],artifact_hashes=artifact_hashes))
    report(summary,comparisons,factorial,selections,decisions)
    print(summary[summary.regime.eq('all')&summary.budget.eq(100)].to_string(index=False));print(decisions)


def verify_statistical(pack,a,cfg,logpath):
    stage=pack['stage'];budget=pack['budget'];target=f'target_train_{budget}'
    groups=['source_train'] if stage=='source' else [target] if stage=='target' else ['source_train',target]
    x=np.concatenate([a[g+'_x'].reshape(len(a[g+'_x']),20) for g in groups]).astype(float);y=np.concatenate([a[g+'_y'] for g in groups]).astype(float)
    assert pack['estimator'].n_features_in_==20
    if pack['name']=='Ridge':
        w=np.ones(len(x)) if len(groups)==1 else np.r_[np.full(5000,len(x)/10000),np.full(budget,len(x)/(2*budget))]
        residual=y-pack['estimator'].predict(x);grad=x.T@(w*residual)-pack['estimator'].coef_
        assert np.linalg.norm(grad)/(1+np.linalg.norm(x.T@(w*y)))<1e-4
    else:
        vg='source_validation' if stage=='source' else 'target_validation';best=float('inf');stale=0;selected=None;values=[]
        for i,z in enumerate(pack['estimator'].staged_predict(a[vg+'_x'].reshape(len(a[vg+'_x']),20)),1):
            mae=float(abs(decode(z,a[vg+'_current_log_T'],cfg)-a[vg+'_truth']).mean());values.append(mae)
            if mae<best-1e-6:best=mae;selected=i;stale=0
            else:stale+=1
            if stale>=(10 if stage=='source' else 15):break
        log=pd.read_csv(logpath);assert np.allclose(log.validation_MAE,values,atol=1e-8) and selected==pack['selected_iteration']


def summarize(p,s):
    p=p.copy();p['error']=abs(p.prediction-p.truth);contrasts=[];factorials=[];selections=[];decisions=[]
    reference_ids=['P','G0','G1','GS','L0','L1','LS','Ridge_target','Ridge_source','Ridge_pool','HistGB_target','HistGB_source','HistGB_pool']
    for direction in DIRECTIONS:
        for budget in BUDGETS:
            base=s[s.direction.eq(direction)&s.budget.eq(budget)&s.regime.eq('all')]
            val=base[base.group.eq('target_validation')&base.model.isin(reference_ids)].sort_values(['MAE','model'])
            selected=val.iloc[0];selections.append(dict(direction=direction,budget=budget,reference_model=selected.model,validation_MAE=float(selected.MAE),selection='Mean validationMAE only;not development winner'))
            q=p[p.direction.eq(direction)&p.budget.eq(budget)]
            for group in ['target_validation','target_evaluation']:
                z=q[q.group.eq(group)];avg=z.groupby(['model','array_row'],as_index=False).agg(day=('day','first'),regime=('regime','first'),error=('error','mean'))
                pivot=avg.pivot(index='array_row',columns='model',values='error');meta=avg.drop_duplicates('array_row').set_index('array_row').reindex(pivot.index)
                days=np.sort(meta.day.unique());daily=pivot.groupby(meta.day).sum().reindex(days);counts=pivot.groupby(meta.day).size().reindex(days).to_numpy()
                draws=np.random.default_rng(20261102).integers(0,len(days),size=(1000,len(days)));denom=counts[draws].sum(1)
                for reference in ['P','G0','G1','GS','R0','RS','R_reset','R_perm','B1','U1','N1','L1',selected.model]:
                    c=pivot.R1.mean();r=pivot[reference].mean();cb=daily.R1.to_numpy()[draws].sum(1)/denom;rb=daily[reference].to_numpy()[draws].sum(1)/denom
                    gains=100*(1-cb/rb);monthly=pivot[['R1',reference]].groupby(pd.to_datetime(meta.day).dt.strftime('%Y-%m')).mean() if reference!='R1' else None
                    contrasts.append(dict(direction=direction,budget=budget,group=group,reference=reference,
                        candidate_MAE=c,reference_MAE=r,gain_percent=100*(1-c/r),day_low=np.quantile(gains,.025),day_high=np.quantile(gains,.975),
                        winning_months=int((monthly.iloc[:,0]<monthly.iloc[:,1]).sum()) if monthly is not None else 0,months=len(monthly) if monthly is not None else 0,
                        reference_is_Bstar=reference==selected.model))
                perrow=(pivot.R0-pivot.R1)-(pivot.G0-pivot.G1)
                dayI=perrow.groupby(meta.day).sum().reindex(days).to_numpy();ib=dayI[draws].sum(1)/denom
                factorials.append(dict(direction=direction,budget=budget,group=group,plain_transfer_gain=float((pivot.G0-pivot.G1).mean()),
                    regime_transfer_gain=float((pivot.R0-pivot.R1).mean()),interaction=float(perrow.mean()),day_low=float(np.quantile(ib,.025)),day_high=float(np.quantile(ib,.975))))
            table=base.pivot(index='model',columns='group',values='MAE')
            v='target_validation';e='target_evaluation';r=table.loc['R1']
            prediction=bool(r[v]<table.loc['G1',v] and 100*(1-r[e]/table.loc['G1',e])>=2 and all(r[e]<=table.loc[m,e] for m in ['P','GS',selected.model]))
            mechanism=bool(all(r[g]<table.loc[m,g] for g in [v,e] for m in ['B1','U1','N1']) and all(x['interaction']>0 for x in factorials if x['direction']==direction and x['budget']==budget))
            head=bool(all(r[g]<table.loc[m,g] for g in [v,e] for m in ['R_reset','R_perm']))
            relevant=[x for x in contrasts if x['direction']==direction and x['budget']==budget and x['reference'] in ['G1','B1','U1','N1','R_reset','R_perm']]
            unresolved=[x['group']+':'+x['reference'] for x in relevant if x['day_low']<=0]
            unresolved+=['factorial:'+x['group'] for x in factorials if x['direction']==direction and x['budget']==budget and x['day_low']<=0]
            point=prediction and mechanism and head
            decisions.append(dict(direction=direction,budget=budget,prediction_conditions=prediction,regime_increment_conditions=mechanism,head_transfer_conditions=head,
                point_conditions_met=point,unresolved_pointwise_intervals=sorted(set(unresolved)),
                development_claim_supported=point and not unresolved,independent_test=False,
                status=('development_signal_complete_requires_independent_validation' if not unresolved else 'point_conditions_met_but_uncertain') if point else 'full_development_claim_not_supported',
                development_vs_G1_gain_percent=float(100*(1-r[e]/table.loc['G1',e])),validation_vs_G1_gain_percent=float(100*(1-r[v]/table.loc['G1',v]))))
    primary=next(x for x in decisions if x['direction']==DIRECTIONS[0] and x['budget']==100)
    return pd.DataFrame(contrasts).drop_duplicates(['direction','budget','group','reference']),pd.DataFrame(factorials),selections,dict(primary=primary,all_cells=decisions,
        conclusion_scope='New five-input TBM5/6 development only;old TBM9/10regime failure unchanged;no certified independent test',new_neural_fits=390,new_statistical_fits=28,historical_neural_total=1041)


def prediction_key(model,budget,seed):
    if model=='P':return 'P'
    if model in FROZEN:return f'{model}_{seed}'
    if model.startswith(('Ridge_','HistGB_')):
        return model+'_b'+str(0 if model.endswith('_source') else budget)
    return f'{model}_b{budget}_{seed}'


def augment_validation_selection(met,selections):
    for row in selections:
        q=met[met.direction.eq(row['direction'])&met.budget.eq(row['budget'])&met.regime.eq('all')]
        for label,model in [('reference',row['reference_model']),('candidate','R1')]:
            v=q[q.model.eq(model)&q.group.eq('target_validation')].sort_values(['MAE','seed']).iloc[0]
            e=q[q.model.eq(model)&q.group.eq('target_evaluation')&q.seed.eq(v.seed)].iloc[0]
            row[label+'_selected_seed']=int(v.seed);row[label+'_single_validation_MAE']=float(v.MAE);row[label+'_single_development_MAE']=float(e.MAE)
            row[label+'_prediction_file']=str(DEST/row['direction']/'predictions'/(prediction_key(model,row['budget'],int(v.seed))+'.csv'))
    return selections


def save_adaptation_selection():
    rows=[]
    for direction in DIRECTIONS:
        for budget in BUDGETS:
            for model_id in TARGETS:
                for seed in SEEDS:
                    p=DEST/direction/'models'/f'{model_id}_b{budget}_{seed}.pt';ck=torch.load(p,weights_only=True)
                    equal=None
                    if ck['best_epoch']==0:
                        before=DEST/direction/'pre_adaptation'/f'{model_id}_b{budget}_{seed}.pt'
                        if before.exists():initial=torch.load(before,weights_only=True)['state_dict']
                        elif model_id in ['G0','R0','L0']:
                            seed_all(seed);initial=Predictor(TARGETS[model_id]).state_dict()
                        else:initial=torch.load(DEST/direction/'models'/f'source_{TARGETS[model_id]}_{seed}.pt',weights_only=True)['state_dict']
                        equal=all(torch.equal(v,initial[k]) for k,v in ck['state_dict'].items());assert equal
                    rows.append(dict(direction=direction,budget=budget,model=model_id,seed=seed,epochs=ck['epochs'],best_epoch=ck['best_epoch'],epoch_zero_selected=ck['best_epoch']==0,initial_state_equality_verified=equal,initial_validation_MAE=ck['initial_objective'],selected_validation_MAE=ck['selected_objective']))
    frame=pd.DataFrame(rows);frame.to_csv(DEST/'adaptation_selection.csv',index=False);return frame


def verify_selected_artifacts(selections):
    count=0
    for row in selections:
        for prefix in ['reference','candidate']:
            p=pd.read_csv(row[prefix+'_prediction_file'],float_precision='round_trip')
            for group,key in [('target_validation',prefix+'_single_validation_MAE'),('target_evaluation',prefix+'_single_development_MAE')]:
                q=p[p.group.eq(group)];assert np.isclose(abs(q.prediction-q.truth).mean(),row[key],atol=1e-7)
            count+=1
    return count


def report(s,c,f,selections,decision):
    text=['# TBM5/6五输入工况迁移GRU固定实验','',
        '日期：2026-11-02。新输入口径的回顾性开发研究，原TBM9/10七输入实验及负结果保留；不是独立测试。','',
        '## 固定任务和证据链','',
        '共同输入F/T/n/v及真实过去相对时间，四次真实观测、20–25秒未来扭矩、同文件／间隔≤60秒／非重叠窗口及P1有效性。不存在的设定量不补零。原GRU3065参数、工况／随机／非工况修正3165、类别偏置3069、LSTM3089。分组阈值只由源训练历史得到，零扭矩标签全部保留。','',
        '两方向各源5000/800窗，目标100⊂500⊂1000，验证1000、开发3000。所有预算共享100训练归一化、标签尺度及目标损失尺度，不称100总标签，也不模拟最初100个连续时刻。源标签早于目标验证，目标适配是固定后期预测起点场景，不主张源模型早于目标设备启动已成熟。','',
        '每预算所有神经模型使用相同轮次／批次上限；预算增大时实际梯度步数随之增加。因此预算曲线反映固定训练规则下的数据预算表现，不是固定计算量的纯样本量因果实验。','',
        'G0/G1为普通GRU仅目标／迁移，R0/R1为工况GRU仅目标／联合源训练后迁移，GS/RS为相应源冻结；R_reset/R_perm仅改变与R1相同源模型的修正头后再同预算适配。B1/U1/N1为类别偏置、非工况容量及随机分组对照，L0/L1/LS为LSTM。P为持久性。统计模型使用原生平方／绝对对数增量损失，池化不等于神经微调。','',
        '## 主预算整体MAE','',
        '表为五种子各自MAE均值，统计模型单次拟合；原导出单位，不跨机器平均，不把平均预测当集成成绩。','',
        '| 方向 | 模型 | 验证MAE | 开发MAE |','| --- | --- | ---: | ---: |']
    for direction in DIRECTIONS:
        q=s[s.direction.eq(direction)&s.budget.eq(100)&s.regime.eq('all')].pivot(index='model',columns='group',values='MAE')
        for name in ['P','G0','G1','GS','R0','R1','RS','R_reset','R_perm','B1','U1','N1','L0','L1','LS','HistGB_target','HistGB_source','HistGB_pool','Ridge_target','Ridge_source','Ridge_pool']:
            text.append(f'| {direction} | {name} | {q.loc[name,"target_validation"]:.2f} | {q.loc[name,"target_evaluation"]:.2f} |')
    text+=['',
        '**主结论：主方向100预算的完整论点未通过。** TBM5→TBM6工况迁移验证MAE416.30，高于普通迁移410.35；开发427.83虽比436.07改善1.89%，仍差于持久性420.72及头重置426.77。失败并非只因未达到预设2%门槛，验证方向和关键对照也未支持。','',
        '**反向存在应保留的局部线索。** TBM6→TBM5的100预算工况源模型验证／开发273.29／398.42，普通迁移277.36／404.83，分别改善1.47%／1.58%；源头重置开发406.96、错配407.87。该预算五个种子均选择epoch0，预测与联合源模型冻结完全相同，收益不能归给目标梯度适配。验证上部分容量／普通迁移差异及2×2交互区间仍跨0；不能提升为完整双向稳定机制。','',
        '![整体与预算比较](figures/budget_mae.png)','',
        '## 工况头相对普通迁移与交互量','',
        '| 方向 | 训练预算 | 验证改善 | 开发改善 | 开发日块95%区间 | 开发2×2交互量 | 交互量日块区间 |','| --- | ---: | ---: | ---: | --- | ---: | --- |']
    for direction in DIRECTIONS:
        for budget in BUDGETS:
            v=c[c.direction.eq(direction)&c.budget.eq(budget)&c.group.eq('target_validation')&c.reference.eq('G1')].iloc[0]
            e=c[c.direction.eq(direction)&c.budget.eq(budget)&c.group.eq('target_evaluation')&c.reference.eq('G1')].iloc[0]
            i=f[f.direction.eq(direction)&f.budget.eq(budget)&f.group.eq('target_evaluation')].iloc[0]
            text.append(f'| {direction} | {budget} | {v.gain_percent:.2f}% | {e.gain_percent:.2f}% | [{e.day_low:.2f}%, {e.day_high:.2f}%] | {i.interaction:.2f} | [{i.day_low:.2f}, {i.day_high:.2f}] |')
    text+=['','I=(E_R0−E_R1)−(E_G0−E_G1)，正值表示工况分组扩大了迁移收益；它不是物理因果识别。所有区间为配对日块描述性区间，不作为独立工程显著性，也不是多比较同时区间。','',
        '## 预定判别及范围','',
        '主方向TBM5→TBM6、主预算100。预测条件为验证优于G1，开发相对G1至少2%且不差于P、GS和验证选定B*；工况增量还需胜过B1/U1/N1且2×2交互正向；头知识还需胜过同骨干重置／错配头。2%是开发设计阈值，不是认证的工程容差。反向和500/1000预算均完整报告，不能用其结果挽救失败主条件。区间跨0的均值收益只作不确定线索。','']
    for row in decision['all_cells']:
        text.append(f'- {row["direction"]}，{row["budget"]}：预测条件={row["prediction_conditions"]}，工况增量={row["regime_increment_conditions"]}，头迁移={row["head_transfer_conditions"]}；完整开发论点支持={row["development_claim_supported"]}。')
    text+=['','![头与容量消融](figures/head_and_capacity_contrasts.png)','',
        '![2×2迁移交互量](figures/factorial_interaction.png)','',
        '## 验证选择与适配诊断','',
        'validation_selection.json同时保存按验证均值选出的常规参照B*、各自按验证选出的单检查点和对应开发成绩；单检查点不替代五种子均值。adaptation_selection.csv列出全部330次目标训练的最佳epoch；选择epoch0仍计已执行训练，且仍使用目标100样本归一化。固定日示例用事前指定seed42，不能当作验证选定部署模型。','',
        '![固定日回放](figures/fixed_day_replay.png)','']
    text+=['','## 数据与机制核验','',
        '逐行从容量缓存独立恢复全部历史、标签、真实时间和源文件，重算训练100归一化与源训练工况阈值；核验预算嵌套与随机分组在共享窗口上一致且保持各预算类别频数。R1/R_reset/R_perm共90个预适配状态逐张量核验同源骨干及头的保留／清零／固定置换。','',
        '源／目标早停、原单位反变换、所有预测、Ridge加权正规方程、HistGB选择前缀及输入哈希均独立复核。390个实际预测产物共1,560,000行；冻结源／统计源／持久性在多预算复用后为1,848,000个评价行，不是新增样本。全部指标见summary.csv，四类／零值分层见metrics.csv，月份见monthly_summary.csv，归因见factorial_interaction.csv和head_intervention_checks.csv。','',
        '新增60源预训练与330目标拟合，共390次神经拟合，另28统计拟合。作为一项固定双向套件，历史由24轮651次更新为25轮1041次；90个预适配状态和冻结评估不计拟合。源模型在三预算共享，不重复计源训练。','',
        '## 后续边界','',
        '保持当前一次完整固定套件，不按开发误差改工况、头、损失或采样。TBM8扩展尚未在本套件训练／评分，另行固定源先成熟的七输入任务；设备／洞线身份和SI单位未认证，当前不主张独立工程、对应地层或真实控制能力。','',
        '```powershell','python analysis/twin56_experiment.py prepare','python -u analysis/twin56_experiment.py train','python -u analysis/verify_twin56_experiment.py','python analysis/plot_twin56_experiment.py','```']
    (DEST/'TBM5与TBM6工况迁移完整实验报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
