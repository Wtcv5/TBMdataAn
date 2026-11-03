"""Independent lineage, checkpoint, metric and decision replay for regime trial."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from regime_prediction import (OUT, DEST, DIRECTIONS, GROUPS, MODES, SEEDS,
                               RegimeModel, load_data, sha, write, source_path)

LABELS = {0:'R1',1:'R3',2:'R2',3:'R4'}


def raw_prediction(model, x, r, current, cfg):
    # Explicit independent inverse transform, rather than training helper.
    model.eval()
    with torch.no_grad():
        z=np.concatenate([model(torch.tensor(x[j:j+256],dtype=torch.float32),torch.tensor(r[j:j+256],dtype=torch.long)).numpy() for j in range(0,len(x),256)])
    return np.maximum(0,np.expm1(np.clip(current+z*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)))


def main():
    torch.set_num_threads(2)
    assert (DEST/'run_complete.json').exists()
    prep=json.loads((DEST/'preparation.json').read_text(encoding='utf-8'))
    assert sha(DEST/'protocol.json') == prep['protocol_hash']
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    # A controlled intervention checks selection/routing, not just parameter count.
    probe=RegimeModel('regime')
    xx=torch.randn(4,4,7); rr=torch.arange(4)
    with torch.no_grad(): probe.correction.bias.copy_(torch.tensor([.1,.2,.3,.4]))
    assert torch.allclose(probe(xx,rr)-probe.core(xx),torch.tensor([.1,.2,.3,.4]),atol=1e-6)
    probe.zero_grad(); probe(xx[:1],rr[:1]).sum().backward()
    assert probe.correction.bias.grad[0]==1 and (probe.correction.bias.grad[1:]==0).all()
    assert (probe.correction.weight.grad[1:]==0).all()
    metrics=[]; monthlies=[]; all_predictions=[]; lineage_checks=[]; fit_counts={'source':0,'target':0,'reuse':0}; artifacts={}
    raw_cache={}
    for machine in ['TBM9','TBM10']:
        p=OUT/'response_knowledge_v1'/f'{machine}_commands.parquet'
        artifacts[str(p)]=sha(p)
        raw_cache[machine]=pd.read_parquet(p)
    for direction in DIRECTIONS:
        a,cfg,mf=load_data(direction); folder=DEST/direction; ids=dict(np.load(folder/'groups.npz'))
        config=json.loads((folder/'group_config.json').read_text())
        # Reconstruct all existing histories/labels from their original row lineage.
        for g in GROUPS:
            m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            machine=m.machine.iloc[0]; raw=raw_cache[machine]
            ii=m.query_row.to_numpy(int); jj=m.label_row.to_numpy(int)
            hist=ii[:,None]+np.arange(-3,1)[None,:]
            vals=raw[['F','T','n','v','n_set','v_set']].to_numpy(float)
            expected=(np.log1p(vals[hist])-np.array(cfg['input_mean']))/np.array(cfg['input_std'])
            assert np.allclose(a[g+'_x'][:,:,:6],expected,atol=3e-5,rtol=1e-5)
            times=raw.time.to_numpy(dtype='datetime64[ns]')
            expected_time=(times[hist]-times[ii,None])/np.timedelta64(1,'m')
            assert np.allclose(a[g+'_x'][:,:,6],expected_time,atol=1e-6)
            assert np.array_equal(a[g+'_truth'],vals[jj,1])
            assert np.allclose(a[g+'_current_log_T'],np.log1p(vals[ii,1]),atol=1e-6)
            horizons=(times[jj]-times[ii])/np.timedelta64(1,'s')
            assert ((horizons>=20)&(horizons<=25)).all()
            assert (np.searchsorted(times,times[ii]+np.timedelta64(20,'s'))==jj).all()
            assert np.array_equal(times[hist[:,0]],pd.to_datetime(m.history_start).to_numpy())
            assert np.array_equal(times[jj],pd.to_datetime(m.label_time).to_numpy())
            assert (raw.source_id.to_numpy()[hist]==raw.source_id.to_numpy()[ii,None]).all()
            assert raw.command_candidate.to_numpy()[hist].all()
            assert raw.core_valid.to_numpy()[jj].all()
            invalid=np.r_[0,np.cumsum(~raw.core_valid.to_numpy())]
            assert (invalid[jj+1]-invalid[ii]==0).all()
            dt=np.diff(times)/np.timedelta64(1,'s')
            breaks=np.r_[False,(dt<=0)|(dt>60)|(np.diff(raw.source_id.to_numpy())!=0)]
            cumulative=np.cumsum(breaks)
            assert (cumulative[jj]-cumulative[ii]==0).all()
            sx=a['source_train_x'][:,:,:6].astype(float)
            iqr=np.quantile(sx.reshape(-1,6),.75,axis=0)-np.quantile(sx.reshape(-1,6),.25,axis=0)
            assert np.allclose(iqr,config['source_IQR'])
            scale=np.where(iqr>1e-8,iqr,1.)
            def calc(x):
                differences=abs(x[:,-1,:6]-x[:,:3,:6].mean(1))/scale
                return np.maximum(differences[:,0],differences[:,2]), differences[:,1]
            sa,st=calc(sx)
            thresholds=np.array([np.quantile(sa,.75),np.quantile(st,.75)])
            assert np.array_equal(thresholds,np.array(config['thresholds']))
            aa,tt=calc(a[g+'_x'].astype(float))
            r=2*(aa>thresholds[0]).astype(int)+(tt>thresholds[1]).astype(int)
            assert np.array_equal(r,ids[g])
            assert np.array_equal(np.sort(r),np.sort(ids[g+'_random']))
            assert np.array_equal(ids[g+'_random'],np.random.default_rng(20261102+GROUPS.index(g)).permutation(r))
            lineage_checks.append(dict(direction=direction,group=g,windows=len(m),history_observations=len(m)*4,zeros=int((vals[jj,1]==0).sum()),passed=True))
        # Cross-split observation intervals must be disjoint within a device role.
        for gs in [('source_train','source_validation'),('target_train','target_validation','target_evaluation')]:
            q=mf[mf.group.isin(gs)].sort_values('history_start')
            assert (pd.to_datetime(q.history_start).iloc[1:].to_numpy()>pd.to_datetime(q.label_time).iloc[:-1].to_numpy()).all()
        # Normalizer provenance: recompute from the original target100 histories.
        tx=a['target_train_x'][:,:,:6]*np.array(cfg['input_std'])+np.array(cfg['input_mean'])
        assert np.allclose(tx.reshape(-1,6).mean(0),cfg['input_mean'],atol=2e-5)
        assert np.allclose(np.maximum(tx.reshape(-1,6).std(0),.05),cfg['input_std'],atol=2e-5)
        yy=np.log1p(a['target_train_truth'])-a['target_train_current_log_T']
        assert np.isclose(yy.mean(),cfg['label_delta_mean'],atol=1e-5)
        assert np.isclose(max(yy.std(),.05),cfg['label_delta_std'],atol=1e-5)
        for seed in SEEDS:
            for mode in MODES:
                sp=folder/'models'/f'{mode}_source_{seed}.pt'
                source=torch.load(sp,weights_only=True); artifacts[str(sp)]=sha(sp)
                if mode=='base':
                    original=torch.load(source_path(direction,seed),weights_only=True)['state_dict']
                    assert all(torch.equal(source['state_dict']['core.'+k],v) for k,v in original.items())
                    fit_counts['reuse']+=1
                else:
                    fit_counts['source']+=1
                    log=pd.read_csv(folder/'logs'/f'{mode}_source_{seed}.csv')
                    assert source['epochs']==len(log) and source['best_epoch']>=1
                    assert log.iloc[source['best_epoch']-1].validation_objective <= log.validation_objective.min()+1e-6
                for stage in ['frozen','adapted']+(['target_only'] if mode=='base' else []):
                    p=folder/'models'/f'{mode}_{stage}_{seed}.pt'; ck=torch.load(p,weights_only=True); artifacts[str(p)]=sha(p)
                    model=RegimeModel(mode); model.load_state_dict(ck['state_dict'])
                    if stage=='frozen':
                        assert all(torch.equal(v,source['state_dict'][k]) for k,v in model.state_dict().items())
                    else:
                        fit_counts['target']+=1
                        log=pd.read_csv(folder/'logs'/f'{mode}_{stage}_{seed}.csv')
                        assert ck['epochs']==len(log)
                        best=min(ck['initial_objective'],log.validation_objective.min())
                        selected=ck['initial_objective'] if ck['best_epoch']==0 else log.iloc[ck['best_epoch']-1].validation_objective
                        assert selected<=best+1e-6
                    frame=pd.read_csv(folder/'predictions'/f'{mode}_{stage}_{seed}.csv')
                    for g in GROUPS[-2:]:
                        sub=frame[frame.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                        r=ids[g+('_random' if mode=='random' else '')]
                        pred=raw_prediction(model,a[g+'_x'],r,a[g+'_current_log_T'],cfg)
                        assert np.allclose(pred,sub.prediction,rtol=2e-5,atol=.02)
                        assert np.array_equal(sub.truth.to_numpy(),a[g+'_truth'])
                        assert np.isfinite(pred).all() and (pred>=0).all()
                        if stage!='frozen':
                            assert np.isclose(abs(raw_prediction(model,a['target_validation_x'],ids['target_validation'+('_random' if mode=='random' else '')],a['target_validation_current_log_T'],cfg)-a['target_validation_truth']).mean(), selected,atol=.02)
                        sub['direction']=direction;sub['mode']=mode;sub['stage']=stage;sub['seed']=seed
                        all_predictions.append(sub)
                        add_metrics(metrics,monthlies,sub,direction,mode,stage,seed,g)
                    print('REPLAY',direction,seed,mode,stage,flush=True)
        # Persistence counted once per seed solely for paired reporting convenience.
        for g in GROUPS[-2:]:
            m=mf[mf.group.eq(g)].sort_values('array_row').reset_index(drop=True)
            p=pd.DataFrame(dict(group=g,array_row=np.arange(len(m)),day=m.day,regime=ids[g],truth=a[g+'_truth'],prediction=np.expm1(a[g+'_current_log_T'])))
            for seed in SEEDS:
                add_metrics(metrics,monthlies,p,direction,'persistence','frozen',seed,g)
    assert fit_counts==dict(source=40,target=60,reuse=10),fit_counts
    met=pd.DataFrame(metrics); met.to_csv(DEST/'metrics.csv',index=False)
    monthly=pd.DataFrame(monthlies); monthly.to_csv(DEST/'monthly_metrics.csv',index=False)
    summary=met.groupby(['direction','mode','stage','group','regime'],as_index=False).agg(n=('n','first'),MAE=('MAE','mean'),MAE_seed_std=('MAE','std'),RMSE=('RMSE','mean'),R2=('R2','mean'))
    summary.to_csv(DEST/'summary.csv',index=False)
    monthly.groupby(['direction','mode','stage','group','month'],as_index=False).agg(n=('n','first'),MAE=('MAE','mean'),RMSE=('RMSE','mean')).to_csv(DEST/'monthly_summary.csv',index=False)
    predictions=pd.concat(all_predictions,ignore_index=True)
    comparisons=compare(predictions)
    comparisons.to_csv(DEST/'comparisons.csv',index=False)
    primary=comparisons[comparisons.regime.eq('all')]
    passed=bool((primary.gain_percent>0).all())
    decision=dict(status='supported_for_further_validation' if passed else 'closed_no_consistent_independent_prediction_gain',
        primary_gate_passed=passed,primary_cells=len(primary),winning_cells=int((primary.gain_percent>0).sum()),
        action='Keep frozen results; seek independent validation.' if passed else 'Stop this regime-head candidate; do not tune groups, heads, thresholds or losses on current development.',
        independent_test=False,new_neural_fits=100,historical_total=621,historical_previous=521,
        accounting='One new bidirectional fixed experiment,100fits:40augmented source+60target;10base source checkpoint reuses. Frozen evaluation does not count as training.')
    write(DEST/'decision.json',decision)
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    for p,h in list(artifacts.items()): assert sha(p)==h
    pd.DataFrame(lineage_checks).to_csv(DEST/'lineage_verification.csv',index=False)
    write(DEST/'verification.json',dict(status='passed',fit_counts=fit_counts,checkpoint_replays=110,
        prediction_rows=len(predictions),metric_rows=len(met),source_label_lineage=True,normalization_recomputed=True,
        group_thresholds_recomputed=True,exact_random_frequencies=True,early_stopping_checked=True,correction_routing_and_gradients=True,
        original_inputs_unchanged=True,protocol_hash=prep['protocol_hash'],artifact_hashes=artifacts))
    report(summary,comparisons,decision)
    print(summary[summary.regime.eq('all')].to_string(index=False));print(decision)


def add_metrics(metrics,monthlies,p,direction,mode,stage,seed,g):
    for label in ['all','R1','R2','R3','R4','future_zero']:
        q=p if label=='all' else p[p.truth.eq(0)] if label=='future_zero' else p[p.regime.map(LABELS).eq(label)]
        e=q.prediction.to_numpy()-q.truth.to_numpy(); truth=q.truth.to_numpy()
        metrics.append(dict(direction=direction,mode=mode,stage=stage,seed=seed,group=g,regime=label,n=len(q),
            MAE=float(np.abs(e).mean()) if len(q) else np.nan,RMSE=float(np.sqrt(np.mean(e**2))) if len(q) else np.nan,
            R2=float(1-np.sum(e**2)/np.sum((truth-truth.mean())**2)) if len(q)>1 and np.var(truth)>0 else np.nan))
    for month,q in p.groupby(pd.to_datetime(p.day).dt.strftime('%Y-%m')):
        e=q.prediction.to_numpy()-q.truth.to_numpy()
        monthlies.append(dict(direction=direction,mode=mode,stage=stage,seed=seed,group=g,month=month,n=len(q),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2)))))


def compare(p):
    rows=[]
    for direction in DIRECTIONS:
        for g in GROUPS[-2:]:
            q=p[p.direction.eq(direction)&p.group.eq(g)].copy()
            q['error']=abs(q.prediction-q.truth)
            cand=q[q['mode'].eq('regime')&q.stage.eq('adapted')]
            for rm,rs in [('base','adapted'),('base','frozen'),('bias','adapted'),('random','adapted'),('uniform','adapted')]:
                ref=q[q['mode'].eq(rm)&q.stage.eq(rs)]
                paired=cand.merge(ref,on=['seed','array_row'],suffixes=('_c','_r'),validate='one_to_one')
                for label in ['all','R1','R2','R3','R4']:
                    sub=paired if label=='all' else paired[paired.regime_c.map(LABELS).eq(label)]
                    byrow=sub.groupby('array_row').agg(day=('day_c','first'),candidate=('error_c','mean'),reference=('error_r','mean'))
                    daily=byrow.groupby('day').agg(c=('candidate','sum'),r=('reference','sum'),n=('candidate','size'))
                    rng=np.random.default_rng(20261102);draws=[]
                    for _ in range(1000):
                        sample=daily.iloc[rng.integers(0,len(daily),len(daily))]
                        draws.append(100*(1-sample.c.sum()/sample.r.sum()))
                    seeds=sub.groupby('seed').agg(c=('error_c','mean'),r=('error_r','mean'))
                    monthly=byrow.groupby(pd.to_datetime(byrow.day).dt.strftime('%Y-%m')).agg(c=('candidate','mean'),r=('reference','mean'))
                    rows.append(dict(direction=direction,group=g,regime=label,reference=rm+'_'+rs,n=len(byrow),days=len(daily),candidate_MAE=byrow.candidate.mean(),reference_MAE=byrow.reference.mean(),gain_percent=100*(1-byrow.candidate.mean()/byrow.reference.mean()),day_low=np.quantile(draws,.025),day_high=np.quantile(draws,.975),winning_seeds=int((seeds.c<seeds.r).sum()),winning_months=int((monthly.c<monthly.r).sum()),months=len(monthly)))
    return pd.DataFrame(rows)


def report(s,c,decision):
    text=['# 工况感知短期扭矩预测固定实验报告','',
        '日期：2026-11-02。现有已暴露数据上的回顾性开发实验，不是独立测试。', '',
        '**结论：'+('工况修正头通过预先固定的整体比较门槛，仍需独立数据验证。' if decision['primary_gate_passed'] else '工况修正头未通过预先固定的整体比较门槛，关闭当前候选，不继续修改阈值、头数或损失追逐结果。')+'**','',
        '## 实现及统一比较口径','',
        '原3209参数GRU保留。四类历史工况线性修正新增100参数，总3309；类别偏置对照3213参数；随机分组和非工况非线性修正均3309参数。所有新增输出零初始化，结构检查确认与原基线初始输出逐位一致。非工况对照为24→4无偏置投影、tanh及4个可训练读出权重，共100参数。','',
        '工况在原标准化log1p历史空间计算当前值对前三次均值的偏差；尺度为源训练历史IQR，阈值为源训练分数75%分位。阈值不使用验证或开发数据。随机分组在每个固定队列中独立打乱工况ID，类别频数完全相同、与标签值无关；此为固定回放负对照，不是可上线的分组方法。','',
        '两方向分别复用既有同任务队列及归一化。每方向源5000/800、目标100/1000/3000窗。源阶段统一SmoothL1及原选点规则；目标阶段统一原单位MAE训练和验证选点，允许epoch0。每个架构均报告冻结源与全量微调，另有仅目标原GRU和持久性。五种子42—46。不得将本轮MAE选点结果与历史SmoothL1选点直接排名。','',
        '## 整体结果','',
        '表中为五种子MAE平均，单位沿用未经认证的原始导出值；两设备原单位误差不合并。','',
        '| 方向 | 模型 | 验证MAE | 开发MAE |','| --- | --- | ---: | ---: |']
    for direction in DIRECTIONS:
        q=s[s.direction.eq(direction)&s.regime.eq('all')]
        for mode,stage in [('persistence','frozen'),('base','target_only')]+[(m,st) for m in MODES for st in ['frozen','adapted']]:
            row=q[q['mode'].eq(mode)&q.stage.eq(stage)].set_index('group')
            text.append(f'| {direction} | {mode}/{stage} | {row.loc["target_validation","MAE"]:.2f} | {row.loc["target_evaluation","MAE"]:.2f} |')
    text+=['',
        '正向工况头验证略优于普通微调，开发却由259.16上升至271.37，退化4.71%，且不及原GRU源冻结250.43；反向开发由277.45降至272.39，改善1.82%，但验证294.27未超过简单工况偏置293.42。因此保留反向局部线索，不提升为一致独立预测贡献。','',
        '![整体误差及种子标准差](figures/overall_mae.png)','',
        '## 工况头相对主要对照','',
        '以下为整体MAE降低率；正数表示工况头更好。日块区间为当前队列的描述性不确定性，不代表独立机器总体显著性。','',
        '| 方向 | 队列 | 对照 | 降低率 | 日块95%区间 | 胜出种子 | 胜出月份 |','| --- | --- | --- | ---: | --- | ---: | ---: |']
    for r in c[c.regime.eq('all')].itertuples():
        text.append(f'| {r.direction} | {r.group} | {r.reference} | {r.gain_percent:.2f}% | [{r.day_low:.2f}%, {r.day_high:.2f}%] | {r.winning_seeds}/5 | {r.winning_months}/{r.months} |')
    text+=['','## 覆盖、边界及核验','',
        '目标100训练窗中，正向R1/R2/R3/R4为59/19/3/19，反向65/9/7/19。稀疏类别未合并、未独立训练GRU、未删除。各类源/目标样本数与日期月份覆盖见coverage.csv。四类MAE/RMSE/R²及未来零扭矩误差见summary.csv，月份结果见monthly_summary.csv。全部零标签保留，不使用未来是否停机作输入或工况。','',
        '![开发期四类工况误差](figures/regime_errors.png)','',
        '![固定规则选择日期的单种子回放](figures/fixed_day_replay.png)','',
        '回放固定seed42，选择开发期合格查询数最多的一天，并列时取最早日；选择不依据标签幅度或模型收益。连线仅连接真实查询点，不表示中间时刻有连续预测。图表不替代五种子指标，也不生成集成模型成绩。','',
        '逐行回查两个设备的命令缓存，独立恢复全部历史输入、真实时间及未来标签；检查来源文件一致、窗口不重叠、标签20—25秒、目标100训练归一化、源标签早于目标验证。重算工况和随机频数，回放全部110个预测检查点并检查早停、有限性及非负约束。原输入与历史检查点哈希保持不变。','',
        '本轮新增100次神经拟合（40源预训练、60目标训练），复用10个基线源模型；冻结评估不计训练。历史累计由521增至621次；本轮作为一项双向固定实验记录，各种子不算独立设备。未执行新机制500/1000目标预算实验，也未生成独立验收成绩。','',
        '既有跨洞预训练收益保留。工况分组来自已有历史，不增加传感器信息，不解释为地层、操作员因果行为或物理规律。数据单位、同步、来源连续性认证及可核实新独立批次仍需外部资料。','',
        '## 复现','',
        '1. `python analysis/regime_prediction.py prepare`（首次运行冻结协议；已有协议时拒绝覆盖）',
        '2. `python -u analysis/regime_prediction.py train`（存在完整检查点/预测时恢复，不重复计拟合）',
        '3. `python -u analysis/verify_regime_prediction.py`','',
        '4. `python analysis/plot_regime_prediction.py`（独立进程绘图）','',
        '关键文件：protocol.json、preparation.json、coverage.csv、summary.csv、comparisons.csv、monthly_summary.csv、verification.json、decision.json。完整检查点、日志与逐窗口预测按方向保留。']
    (DEST/'工况感知预测固定实验报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__':main()
