"""D3-5 fixed non-neural conditional-response probes; no architecture search."""
import json,hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from prepare_physical_response import OUT,DEST


def main():
    a=dict(np.load(DEST/'physical_inputs.npz'))
    mf=pd.read_csv(OUT/'twin_operator_transport_v1/query_manifest.csv')
    z={name:{k[len(name)+1:]:v for k,v in a.items() if k.startswith(name+'_')} for name in ['source','query','archive']}
    fit=a['source_fit'];s=z['source'];q=z['query'];p=z['archive']
    protocol=dict(stage='D3-5 non-neural diagnostic fixed before new response results',
        tasks={'level':'log current torque conditioned on log(F,p,n); target current T never enters matching or conditioner inputs',
               'increment':'log1p future T minus log1p current T; physical conditions, observed history and actual past timing; no future inputs'},
        conditioner='HistGB absolute_error;80iterations,7leaves,min20leaf,L2.1,learningrate.1,seed42,no earlystop or selection',
        source_fit='437 existing source training windows with raw-valid history and labels mature before earliest paired target history',
        matches='Up to4nearest correct-bin mature source archive records; wrong-bin records nearest to correct records without replacement; global matched uses same budget; RMS caliper source-fit cross-bin nearest95th percentile',
        budget='Common global conditioner in all arms; local/wrong/global matched arms same archival response count; target median offset only on same common training cohort, no validation selection',
        cohorts='Primary raw-valid, common-input-support candidates; predeclared slow-history subset reported separately without changing fits',
        decision='Local route requires beneficial correct response vs wrong and global on meaningful predefined domain; absence or insufficient support stops local claim; no significance/all-seed requirement',
        independent_test=False,unit_certification=False,neural_fits=0,
        limitations=['Candidate chainage only','Recorded p potentially algebraic, not independent rock property',
                    'Conditioning observational, not causal','Level diagnostic not future forecasting','Already examined developmental time periods'])
    (DEST/'response_probe_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    metrics=[];predictions=[];coverage=[];matches=[];blocks=[];surfaces=[];causal_checks=0
    for task in ['level','increment']:
        x={name:(v['physical'] if task=='level' else np.c_[v['physical'],v['history']]) for name,v in z.items()}
        y={name:(np.log1p(v['current']) if task=='level' else v['delta']) for name,v in z.items()}
        scale=np.maximum(x['source'][fit].std(0),.05)
        xf=x['source'][fit];bf=s['bins'][fit];near=[]
        for i in range(len(xf)):
            other=np.flatnonzero(bf!=bf[i])
            if len(other):near.append(float(np.sqrt(np.mean(((xf[other]-xf[i])/scale)**2,1)).min()))
        caliper=float(np.quantile(near,.95))
        model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=80,max_leaf_nodes=7,
             min_samples_leaf=20,l2_regularization=.1,learning_rate=.1,early_stopping=False,random_state=42)
        model.fit(xf,y['source'][fit])
        base=model.predict(x['query']);res=y['archive']-model.predict(x['archive'])
        pp=model.predict(x['source'][fit]);surfaces.append(dict(task=task,fit_rows=int(fit.sum()),
            in_sample_log_MAE=float(np.abs(pp-y['source'][fit]).mean()),caliper=caliper,
            input_features=x['source'].shape[1],scope='diagnostic fit, in-sample error is not evidence of transfer'))
        controls={k:np.full(len(mf),np.nan) for k in ['global_prior','correct','wrong','global_matched','response_permuted']}
        qualified=np.zeros(len(mf),bool)
        rng=np.random.default_rng(20261101)
        for i in range(len(mf)):
            if not q['valid'][i]:status='invalid_raw_history';coverage.append(dict(task=task,array_row=i,group=mf.group.iloc[i],status=status));continue
            available=np.flatnonzero(p['valid']&(p['maturity']<q['start'][i]))
            correct=available[p['bins'][available]==q['bins'][i]]
            wrong=available[p['bins'][available]!=q['bins'][i]]
            if not len(correct) or not len(wrong):
                coverage.append(dict(task=task,array_row=i,group=mf.group.iloc[i],status='no_mature_valid_pair'));continue
            dist=np.sqrt(np.mean(((x['archive']-x['query'][i])/scale)**2,1))
            ci=correct[np.argsort(dist[correct],kind='stable')[:4]]
            wi=[]
            for c in ci:
                allowed=wrong[~np.isin(wrong,wi)]
                if not len(allowed):break
                pair=np.sqrt(np.mean(((x['archive'][allowed]-x['archive'][c])/scale)**2,1))
                wi.append(int(allowed[np.argmin(pair)]))
            wi=np.array(wi,int)
            if len(wi)!=len(ci):
                coverage.append(dict(task=task,array_row=i,group=mf.group.iloc[i],status='wrong_budget_insufficient'));continue
            gi=available[np.argsort(dist[available],kind='stable')[:len(ci)]]
            pairdist=np.sqrt(np.mean(((x['archive'][ci]-x['archive'][wi])/scale)**2,1))
            ok=max(dist[ci].max(),dist[wi].max(),dist[gi].max(),pairdist.max())<=caliper
            coverage.append(dict(task=task,array_row=i,group=mf.group.iloc[i],status='common_support' if ok else 'weak_overlap'))
            if not ok:continue
            qualified[i]=True
            for name,ix in [('correct',ci),('wrong',wi),('global_matched',gi)]:
                controls[name][i]=base[i]+float(np.median(res[ix]))
                assert (p['maturity'][ix]<q['start'][i]).all()
                for j in ix:
                    matches.append(dict(task=task,array_row=i,control=name,archive_row=int(j),source_bin=int(p['bins'][j]),query_bin=int(q['bins'][i]),
                        maturity=float(p['maturity'][j]),query_start=float(q['start'][i]),distance=float(dist[j])))
                causal_checks+=len(ix)
            controls['global_prior'][i]=base[i]
            # Query-specific, already mature, operating-near response permutation.
            # Original correct inputs held; donor residuals from nearest available
            # up to32 records. No future target or not-yet-mature donor admitted.
            donors=available[dist[available]<=caliper]
            donors=donors[np.argsort(dist[donors],kind='stable')[:32]]
            ix=rng.choice(donors,size=len(ci),replace=len(donors)<len(ci))
            controls['response_permuted'][i]=base[i]+float(np.median(res[ix]))
        train=qualified & mf.group.eq('target_train').to_numpy()
        if train.sum()<3:
            print(task,'too few paired training records',train.sum(),flush=True);continue
        offsets={name:float(np.median(y['query'][train]-pred[train])) for name,pred in controls.items()}
        for name,pred in controls.items():
            adjusted=pred+offsets[name]
            truth=q['current'] if task=='level' else q['truth']
            rawpred=np.maximum(0,np.expm1(np.clip(adjusted+(0 if task=='level' else np.log1p(q['current'])),-20,20)))
            for split in ['target_train','target_validation','target_evaluation']:
                for regime in ['common_support','slow_history']:
                    mask=qualified & mf.group.eq(split).to_numpy()
                    if regime=='slow_history':mask &= q['slow']
                    ix=np.flatnonzero(mask)
                    if not len(ix):continue
                    err=np.abs(rawpred[ix]-truth[ix]);persist=np.abs(q['current'][ix]-truth[ix])
                    metrics.append(dict(task=task,model=name,group=split,regime=regime,n=len(ix),
                        sections=int(len(np.unique(q['bins'][ix]))),MAE=float(err.mean()),
                        persistence_MAE=float(persist.mean()) if task=='increment' else np.nan,
                        target_offset=offsets[name],train_rows=int(train.sum()),zero_T_labels=int((truth[ix]==0).sum())))
                    for j in ix:predictions.append(dict(task=task,model=name,group=split,regime=regime,array_row=int(j),
                        candidate_bin=int(q['bins'][j]),truth=float(truth[j]),prediction=float(rawpred[j])))
        print(task,'qualified',[(g,int((qualified & mf.group.eq(g).to_numpy()).sum())) for g in mf.group.unique()],flush=True)
    m=pd.DataFrame(metrics);pr=pd.DataFrame(predictions)
    for name,data in [('response_probe_metrics',m),('response_probe_predictions',pr),('response_probe_coverage',pd.DataFrame(coverage)),
                      ('response_probe_matches',pd.DataFrame(matches)),('response_surface_diagnostics',pd.DataFrame(surfaces))]:
        data.to_csv(DEST/(name+'.csv'),index=False)
    comparisons=[]
    for (task,split,regime),g in pr.groupby(['task','group','regime']):
        pivot=g.pivot(index=['array_row','candidate_bin'],columns='model',values='prediction')
        truth=g.drop_duplicates(['array_row','candidate_bin']).set_index(['array_row','candidate_bin']).truth.reindex(pivot.index)
        error=pivot.sub(truth,axis=0).abs();block=error.groupby(level='candidate_bin').mean()
        for ref in ['wrong','global_prior','global_matched','response_permuted']:
            gain=100*(1-error.correct.mean()/error[ref].mean())
            comparisons.append(dict(task=task,group=split,regime=regime,reference=ref,correct_MAE=float(error.correct.mean()),
                reference_MAE=float(error[ref].mean()),gain_percent=float(gain),winning_sections=int((block.correct<block[ref]).sum()),sections=len(block)))
    pd.DataFrame(comparisons).to_csv(DEST/'response_probe_comparisons.csv',index=False)
    (DEST/'response_probe_verification.json').write_text(json.dumps(dict(status='passed',neural_fits=0,
        diagnostic_HistGB_fits=2,matched_response_records_checked=causal_checks,no_validation_or_evaluation_selection=True,
        earliest_target_history=float(q['start'].min()),latest_global_source_label=float(s['maturity'][fit].max()),
        physics_input_sha256=hashlib.sha256((DEST/'physical_inputs.npz').read_bytes()).hexdigest(),
        label_caveat='All original labels retained in input; restricted diagnostic cohorts explicitly reported; no independent test'),indent=2),encoding='utf-8')
    print(m.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
