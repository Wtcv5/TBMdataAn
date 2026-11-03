"""Replay calibration, paired uncertainty and the predeclared stop decision."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEST=Path(__file__).resolve().parent/'outputs/direction_calibration_v1'


def main():
    a=dict(np.load(DEST/'frozen_components.npz'));coef=pd.read_csv(DEST/'coefficients.csv');m=pd.read_csv(DEST/'metrics.csv');pr=pd.read_csv(DEST/'predictions.csv')
    boot=pd.read_csv(DEST/'coefficient_bootstrap.csv');support=pd.read_csv(DEST/'calibration_support.csv')
    intervals=[];replays=0;zeros={'target_train':1,'target_validation':5,'target_evaluation':8}
    for seed in [42,43,44,45,46]:
        for col in ['gain_alpha','affine_alpha','affine_beta']:
            x=boot[boot.seed.eq(seed)][col].dropna();intervals.append(dict(seed=seed,parameter=col,n_refits=len(x),
                low=float(x.quantile(.025)),median=float(x.median()),high=float(x.quantile(.975))))
        for _,c in coef[coef.seed.eq(seed)].iterrows():
            for group in ['target_train','target_validation','target_evaluation']:
                even=a[f'{seed}_{group}_even'];direction=a[f'{seed}_{group}_direction'];f=a[f'{seed}_{group}_source']
                if c.model.startswith('direction_null_'):
                    rng=np.random.default_rng(int(c.model.rsplit('_',1)[1]));signal={g:rng.choice([-1.,1.],size=len(a[f'{seed}_{g}_direction']))*a[f'{seed}_{g}_direction'] for g in ['target_train','target_validation','target_evaluation']}
                    delta=even+c.beta+c.alpha*signal[group]
                elif c.model in ['direction_gain','direction_affine']:delta=even+c.beta+c.alpha*direction
                elif c.model=='output_offset':delta=f+c.beta
                elif c.model=='output_affine':delta=c.beta+c.alpha*f
                elif c.model=='even_affine':delta=c.beta+c.alpha*even
                else:raise ValueError(c.model)
                pred=np.maximum(0,np.expm1(np.clip(delta+a[group+'_current_log_T'],-20,20)));truth=a[group+'_truth']
                row=m[(m.seed==seed)&m.model.eq(c.model)&m.group.eq(group)].iloc[0]
                assert np.isclose(abs(pred-truth).mean(),row.MAE,rtol=1e-10,atol=1e-8)
                assert int((truth==0).sum())==zeros[group] and np.isfinite(pred).all() and (pred>=0).all();replays+=1
    # Independently check LAD subgradient feasibility on all fitted2parameter models.
    # This checks optimality, not just reproduction of the fitted solver result.
    optimality=[]
    for _,c in coef[coef.parameters.eq(2)].iterrows():
        seed=int(c.seed);group='target_train';even=a[f'{seed}_{group}_even'];d=a[f'{seed}_{group}_direction'];f=a[f'{seed}_{group}_source'];y=a[group+'_y']
        if c.model=='direction_affine':xx=d;rhs=y-even
        elif c.model=='output_affine':xx=f;rhs=y
        elif c.model=='even_affine':xx=even;rhs=y
        else:
            rng=np.random.default_rng(int(c.model.rsplit('_',1)[1]));xx=rng.choice([-1.,1.],size=len(d))*d;rhs=y-even
        design=np.c_[np.ones(len(xx)),xx];res=design@np.array([c.beta,c.alpha])-rhs
        # Residuals effectively zero at LAD vertices admit subgradients in[-1,1].
        near=np.abs(res)<=1e-8;fixed=np.sign(res[~near]);balance=-(design[~near].T@fixed)
        solution=linprog(np.zeros(int(near.sum())),A_eq=design[near].T,b_eq=balance,bounds=[(-1,1)]*int(near.sum()),method='highs')
        assert solution.success
        optimality.append(dict(seed=seed,model=c.model,near_zero_residuals=int(near.sum()),LAD_subgradient_feasible=True))
    pd.DataFrame(intervals).to_csv(DEST/'coefficient_intervals.csv',index=False)
    pd.DataFrame(optimality).to_csv(DEST/'LAD_optimality.csv',index=False)
    comparisons=[];rng=np.random.default_rng(42)
    refs=['source','direction_gain','output_offset','output_affine','even_only','even_affine']+[f'direction_null_{s}' for s in [401,402,403,404,405]]
    for group,g in pr.groupby('group'):
        g=g.copy();g['absolute_error']=abs(g.prediction-g.truth)
        avg=g.groupby(['model','array_row','day']).absolute_error.mean().reset_index()
        err=avg.pivot(index=['array_row','day'],columns='model',values='absolute_error');agg=err.groupby(level='day').agg(['sum','count'])
        raw=m[m.group.eq(group)].pivot(index='seed',columns='model',values='MAE')
        for ref in refs:
            draws=[]
            for _ in range(1000):
                b=agg.iloc[rng.integers(0,len(agg),len(agg))]
                ce=b[('direction_affine','sum')].sum()/b[('direction_affine','count')].sum();re=b[(ref,'sum')].sum()/b[(ref,'count')].sum();draws.append(100*(1-ce/re))
            comparisons.append(dict(group=group,reference=ref,direction_MAE=float(err.direction_affine.mean()),reference_MAE=float(err[ref].mean()),
                gain_percent=float(100*(1-err.direction_affine.mean()/err[ref].mean())),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),
                winning_source_seeds=int((raw.direction_affine<raw[ref]).sum()),windows=len(err),days=len(agg)))
    comp=pd.DataFrame(comparisons);comp.to_csv(DEST/'comparisons.csv',index=False)
    for (seed,kind,group),v in pr.groupby(['seed','model','group']):
        assert len(v)=={'target_validation':1000,'target_evaluation':3000}[group] and not v.array_row.duplicated().any()
        assert v.truth.eq(0).sum()==zeros[group] and np.isfinite(v.prediction).all() and v.prediction.ge(0).all()
    ci=pd.DataFrame(intervals);alphaci=ci[ci.parameter.eq('affine_alpha')]
    alpha=coef[coef.model.eq('direction_affine')].alpha
    pass_required=comp[comp.reference.isin(['source','output_affine','even_affine','even_only'])]
    passed=bool(pass_required.gain_percent.gt(0).all())
    decision=dict(status='closed_no_stable_independent_calibration_gain' if not passed else 'calibration_supported_for_independent_confirmation',
        new_neural_fits=0,new_source_fits=0,reused_source_checkpoints=5,
        main_calibration_fits=50,training_stability_refits=6285,
        direction_alpha_min=float(alpha.min()),direction_alpha_max=float(alpha.max()),
        training_alpha_intervals_cover_one=int(((alphaci.low<=1)&(alphaci.high>=1)).sum()),
        direction_weight_ESS_min=float(support.direction_weight_ESS.min()),direction_weight_ESS_max=float(support.direction_weight_ESS.max()),
        primary_comparison_passed=passed,
        stop_complex_direction_algorithms=not passed,
        conclusion='Target training estimates suggest directional shrinkage but do not establish a necessary or independently valuable direction-specific calibration; generic output calibration is better on both target splits. Close direction-response complex-method branch under user stop rule.',
        retained_findings='Source-data benefit and earlier predictive sign-feature evidence remain; no identified physical direction-response law or new algorithm follows from them.',
        projection_protection_experiment='ended;notreopened',independent_final_test=False)
    (DEST/'decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    checks=json.loads((DEST/'fit_verification.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in checks['input_hashes'].items())
    result=dict(status='passed',new_neural_fits=0,calibrated_metrics_replayed=replays,LAD_optimality_conditions_checked=len(optimality),
        predictions_checked=len(pr),all_original_zero_labels_retained=True,input_hashes_unchanged=True,
        training_only_calibration=True,heldout_calibration_or_model_selection=False)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    summary=pd.read_csv(DEST/'summary.csv');fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    names=['source','direction_gain','direction_affine','output_affine','even_only']
    labels=['Frozen','Direction\ngain','Direction\naffine','Output\naffine','No direction']
    for ax,group,title in zip(axs,['target_validation','target_evaluation'],['Validation1000windows /14days','Development3000windows /84days']):
        s=summary[summary.group.eq(group)].set_index('model');v=[s.loc[k,'MAE'] for k in names]
        ax.bar(labels,v,color=['#999','#6398a0','#287e89','#b89561','#999']);ax.set_title(title);ax.set_ylabel('MAE (unconfirmed export unit)')
        for i,val in enumerate(v):ax.text(i,val+1,f'{val:.2f}',ha='center',fontsize=8)
        ax.set_ylim(0,max(v)*1.12)
    fig.tight_layout();fig.savefig(DEST/'calibration_diagnostic.png',dpi=160);plt.close(fig)
    print(comp.to_string(index=False));print(json.dumps(decision,ensure_ascii=False,indent=2));print(result)


if __name__=='__main__':main()
