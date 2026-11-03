"""Replay all benchmark artifacts; make validation-only selections and tables."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from prediction_benchmarks import (DEST, OLD, OUT, DIRECTIONS, GROUPS, SEEDS,
    TREE_STAGES, LSTMPredictor, load_data, sha, write)
from regime_prediction import RegimeModel

LABELS={0:'R1',1:'R3',2:'R2',3:'R4'}


def decode(z,cur,cfg):
    return np.expm1(np.clip(cur+np.asarray(z)*cfg['label_delta_std']+cfg['label_delta_mean'],-20,20)).clip(min=0)


def replay_neural(model,x,cur,cfg):
    model.eval()
    with torch.no_grad():
        z=np.concatenate([model(torch.tensor(x[i:i+256],dtype=torch.float32),torch.zeros(min(256,len(x)-i),dtype=torch.long)).numpy() for i in range(0,len(x),256)])
    return decode(z,cur,cfg)


def replay_statistical(pack,x,cur,cfg):
    xx=x.reshape(len(x),28)
    if pack['model_name']=='ridge':z=pack['estimator'].predict(xx)
    else:
        z=next(z for i,z in enumerate(pack['estimator'].staged_predict(xx),1) if i==pack['selected_iteration'])
    return decode(z,cur,cfg)


def metrics_for(p):
    result=[]
    for label in ['all','R1','R2','R3','R4','future_zero']:
        q=p if label=='all' else p[p.truth.eq(0)] if label=='future_zero' else p[p.regime.map(LABELS).eq(label)]
        y=q.truth.to_numpy();e=q.prediction.to_numpy()-y;b=abs(q.persistence.to_numpy()-y)
        result.append(dict(regime=label,n=len(q),days=q.day.nunique(),MAE=float(abs(e).mean()) if len(q) else np.nan,
            RMSE=float(np.sqrt(np.mean(e**2))) if len(q) else np.nan,
            R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)) if len(y)>1 and np.var(y)>0 else np.nan,
            skill_percent=float(100*(1-abs(e).mean()/b.mean())) if len(q) and b.mean()>0 else np.nan))
    return result


def check_selection(ck,log):
    assert ck['epochs']==len(log)
    initial=ck['initial_objective'] if ck['stage']!='source_pretrain' else float('inf')
    selected=initial if ck['best_epoch']==0 else log.iloc[ck['best_epoch']-1].validation_objective
    assert selected<=min(initial,log.validation_objective.min())+1e-6
    return selected


def main():
    assert (DEST/'run_complete.json').exists()
    prep=json.loads((DEST/'preparation.json').read_text())
    assert sha(DEST/'protocol.json')==prep['protocol_hash']
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    oldv=json.loads((OLD/'verification.json').read_text())
    for machine in ['TBM9','TBM10']:
        path=str(OUT/'response_knowledge_v1'/f'{machine}_commands.parquet')
        assert sha(path)==oldv['artifact_hashes'][path]
    predictions=[];metrics=[];months=[];checks=[];artifacts={};neural_fits=0;statistical_fits=0
    for direction in DIRECTIONS:
        a,cfg,mf=load_data(direction);folder=DEST/direction
        ids=dict(np.load(OLD/direction/'groups.npz'))
        for seed in SEEDS:
            p=folder/'models'/f'lstm_source_pretrain_{seed}.pt';ck=torch.load(p,weights_only=True)
            model=LSTMPredictor();model.load_state_dict(ck['state_dict']);artifacts[str(p)]=sha(p)
            log=pd.read_csv(folder/'logs'/f'lstm_source_pretrain_{seed}.csv');selected=check_selection(ck,log)
            model.eval()
            with torch.no_grad():
                x=torch.tensor(a['source_validation_x'],dtype=torch.float32); y=torch.tensor(a['source_validation_y'],dtype=torch.float32)
                actual=float(torch.nn.functional.smooth_l1_loss(model(x),y))
            assert np.isclose(actual,selected,atol=1e-6)
            assert sum(p.numel() for p in model.parameters())==3257
            neural_fits+=1
        for path in sorted((folder/'predictions').glob('*.csv')):
            p=pd.read_csv(path);name=p.model.iloc[0];stage=p.stage.iloc[0];seed=int(p.seed.iloc[0])
            assert len(p)==4000 and not p.duplicated(['group','array_row']).any()
            assert p.direction.eq(direction).all() and p.model.eq(name).all() and p.stage.eq(stage).all() and p.seed.eq(seed).all()
            if name in ['gru','lstm']:
                if name=='gru':
                    oldstage={'source_frozen':'frozen','finetune':'adapted','target_only':'target_only'}[stage]
                    cp=OLD/direction/'models'/f'base_{oldstage}_{seed}.pt';model=RegimeModel('base')
                else:cp=folder/'models'/f'lstm_{stage}_{seed}.pt';model=LSTMPredictor()
                ck=torch.load(cp,weights_only=True);model.load_state_dict(ck['state_dict']);artifacts[str(cp)]=sha(cp)
                if name=='lstm' and stage=='source_frozen':
                    source=torch.load(folder/'models'/f'lstm_source_pretrain_{seed}.pt',weights_only=True)['state_dict']
                    assert all(torch.equal(v,source[k]) for k,v in model.state_dict().items())
                elif name=='lstm':
                    neural_fits+=1
                    log=pd.read_csv(folder/'logs'/f'lstm_{stage}_{seed}.csv');selected=check_selection(ck,log)
                    vp=replay_neural(model,a['target_validation_x'],a['target_validation_current_log_T'],cfg)
                    assert np.isclose(abs(vp-a['target_validation_truth']).mean(),selected,atol=.02)
            elif name in ['ridge','histgb']:
                cp=folder/'models'/f'{name}_{stage}.joblib';pack=joblib.load(cp);artifacts[str(cp)]=sha(cp);statistical_fits+=1
                expected=['source_train'] if stage=='source_frozen' else ['target_train'] if stage=='target_only' else ['source_train','target_train']
                assert pack['train_groups']==expected and pack['estimator'].n_features_in_==28
                if name=='ridge':
                    # Weighted normal-equation residual confirms the declared training groups/weights without a refit.
                    xx=np.concatenate([a[g+'_x'].reshape(len(a[g+'_x']),28) for g in expected]).astype(float)
                    yy=np.concatenate([a[g+'_y'] for g in expected]).astype(float)
                    w=np.ones(len(xx)) if len(expected)==1 else np.r_[np.full(5000,.51),np.full(100,25.5)]
                    residual=yy-pack['estimator'].predict(xx)
                    grad=xx.T@(w*residual)-pack['estimator'].coef_
                    assert np.linalg.norm(grad)/(1+np.linalg.norm(xx.T@(w*yy)))<1e-4
                    assert abs(np.sum(w*residual))/(1+np.sum(w*abs(yy)))<1e-4
                else:
                    log=pd.read_csv(folder/'logs'/f'histgb_{stage}.csv');g=pack['selection_group']
                    best=float('inf');stale=0;selected=None;seen=[]
                    for i,z in enumerate(pack['estimator'].staged_predict(a[g+'_x'].reshape(len(a[g+'_x']),28)),1):
                        mae=float(abs(decode(z,a[g+'_current_log_T'],cfg)-a[g+'_truth']).mean());seen.append(mae)
                        if mae<best-1e-6:best=mae;selected=i;stale=0
                        else:stale+=1
                        if stale>=(10 if stage=='source_frozen' else 15):break
                    assert selected==pack['selected_iteration'] and np.allclose(log.validation_MAE,seen,atol=1e-8)
                    assert pack['estimator'].n_iter_==(60 if stage=='source_frozen' else 100)
            for g in GROUPS[-2:]:
                q=p[p.group.eq(g)].sort_values('array_row').reset_index(drop=True)
                assert np.array_equal(q.array_row.to_numpy(),np.arange(len(a[g+'_truth'])))
                assert np.array_equal(q.truth.to_numpy(),a[g+'_truth'])
                assert np.array_equal(q.regime.to_numpy(),ids[g])
                m=mf[mf.group.eq(g)].sort_values('array_row')
                assert np.array_equal(q.day.to_numpy(),m.day.to_numpy())
                assert np.array_equal(q.query_time.to_numpy(),m.query_time.to_numpy())
                if name in ['gru','lstm']:expected=replay_neural(model,a[g+'_x'],a[g+'_current_log_T'],cfg)
                elif name=='persistence':expected=np.expm1(a[g+'_current_log_T'])
                else:expected=replay_statistical(pack,a[g+'_x'],a[g+'_current_log_T'],cfg)
                assert np.allclose(expected,q.prediction,atol=.02,rtol=2e-5)
                assert np.isfinite(q.prediction).all() and q.prediction.ge(0).all()
                for row in metrics_for(q):metrics.append(dict(direction=direction,model=name,stage=stage,seed=seed,group=g,**row))
                for month,part in q.groupby(pd.to_datetime(q.day).dt.strftime('%Y-%m')):
                    e=part.prediction-part.truth
                    months.append(dict(direction=direction,model=name,stage=stage,seed=seed,group=g,month=month,n=len(part),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2)))))
                checks.append(dict(direction=direction,model=name,stage=stage,seed=seed,group=g,n=len(q),passed=True))
            artifacts[str(path)]=sha(path);predictions.append(p)
            print('REPLAY',direction,name,stage,seed,flush=True)
    assert neural_fits==30 and statistical_fits==12
    p=pd.concat(predictions,ignore_index=True);met=pd.DataFrame(metrics)
    assert len(p)==296000 and len(predictions)==74
    met.to_csv(DEST/'metrics.csv',index=False)
    summary=met.groupby(['direction','model','stage','group','regime'],as_index=False).agg(n=('n','first'),runs=('seed','nunique'),MAE=('MAE','mean'),MAE_seed_std=('MAE','std'),RMSE=('RMSE','mean'),R2=('R2','mean'),skill_percent=('skill_percent','mean'))
    summary.to_csv(DEST/'summary.csv',index=False)
    monthly=pd.DataFrame(months);monthly.to_csv(DEST/'monthly_metrics.csv',index=False)
    monthly.groupby(['direction','model','stage','group','month'],as_index=False).agg(n=('n','first'),runs=('seed','nunique'),MAE=('MAE','mean')).to_csv(DEST/'monthly_summary.csv',index=False)
    comparisons=paired_comparisons(p);comparisons.to_csv(DEST/'comparisons.csv',index=False)
    selections=[]
    for direction in DIRECTIONS:
        val=summary[summary.direction.eq(direction)&summary.group.eq('target_validation')&summary.regime.eq('all')].sort_values(['MAE','model','stage'])
        chosen=val.iloc[0];dev=summary[summary.direction.eq(direction)&summary.model.eq(chosen.model)&summary.stage.eq(chosen.stage)&summary.group.eq('target_evaluation')&summary.regime.eq('all')].iloc[0]
        seedmetrics=met[met.direction.eq(direction)&met.model.eq(chosen.model)&met.stage.eq(chosen.stage)&met.group.eq('target_validation')&met.regime.eq('all')].sort_values(['MAE','seed'])
        seed=int(seedmetrics.iloc[0].seed)
        single=met[met.direction.eq(direction)&met.model.eq(chosen.model)&met.stage.eq(chosen.stage)&met.seed.eq(seed)&met.group.eq('target_evaluation')&met.regime.eq('all')].iloc[0]
        selections.append(dict(direction=direction,model=chosen.model,stage=chosen.stage,validation_MAE=float(chosen.MAE),development_MAE_seed_mean=float(dev.MAE),single_validation_selected_seed=seed,single_development_MAE=float(single.MAE),selection='Architecture/stage by mean validationMAE;single seed by validationMAE;no development selection.'))
    write(DEST/'validation_selection.json',selections)
    pd.DataFrame(checks).to_csv(DEST/'replay_checks.csv',index=False)
    assert all(sha(p)==h for p,h in prep['input_hashes'].items())
    write(DEST/'verification.json',dict(status='passed',new_neural_fits=neural_fits,new_statistical_fits=statistical_fits,
        new_neural_total=651,reused_gru_checkpoints=30,predictive_artifact_replays=74,prediction_rows=len(p),metric_rows=len(met),
        exact_original_queues=True,zero_labels_retained=True,statistical_ridge_normal_equations=True,histgb_prefix_selection_recomputed=True,
        lstm_source_and_target_early_stopping_recomputed=True,independent_test=False,protocol_hash=prep['protocol_hash'],artifact_hashes=artifacts))
    write_report(summary,comparisons,selections)
    print(summary[summary.regime.eq('all')].to_string(index=False));print(selections)


def paired_comparisons(p):
    rows=[]
    p=p.copy();p['error']=abs(p.prediction-p.truth)
    for direction in DIRECTIONS:
        for g in GROUPS[-2:]:
            q=p[p.direction.eq(direction)&p.group.eq(g)]
            avg=q.groupby(['model','stage','array_row'],as_index=False).agg(day=('day','first'),error=('error','mean'))
            reference=avg[avg.model.eq('gru')&avg.stage.eq('finetune')]
            for (name,stage),candidate in avg.groupby(['model','stage']):
                paired=candidate.merge(reference,on='array_row',suffixes=('_c','_r'),validate='one_to_one')
                assert np.array_equal(paired.day_c,paired.day_r)
                daily=paired.groupby('day_c').agg(c=('error_c','sum'),r=('error_r','sum'))
                rng=np.random.default_rng(20261102);draws=rng.integers(0,len(daily),size=(1000,len(daily)))
                gains=100*(1-daily.c.to_numpy()[draws].sum(1)/daily.r.to_numpy()[draws].sum(1))
                monthly=paired.groupby(pd.to_datetime(paired.day_c).dt.strftime('%Y-%m')).agg(c=('error_c','mean'),r=('error_r','mean'))
                rows.append(dict(direction=direction,group=g,model=name,stage=stage,reference='gru_finetune',n=len(paired),
                    candidate_MAE=float(paired.error_c.mean()),reference_MAE=float(paired.error_r.mean()),
                    gain_percent=float(100*(1-paired.error_c.mean()/paired.error_r.mean())),day_low=float(np.quantile(gains,.025)),day_high=float(np.quantile(gains,.975)),winning_months=int((monthly.c<monthly.r).sum()),months=len(monthly)))
    return pd.DataFrame(rows)


def write_report(s,c,selections):
    text=['# 同协议主流预测基线报告','',
        '日期：2026-11-02。使用已有暴露双向数据，属于回顾性开发比较，不是独立验收。','',
        '**结论：原GRU在正向保留竞争力，但没有一个已验证可跨两个方向和时期稳定胜出的模型。反向验证选出的Ridge合并模型开发明显退化，不能用开发赢家事后替换。常规基线补齐不等于核心新方法或工程验收已成立。**','',
        '正向原GRU冻结源/微调开发MAE为250.43/259.16，仅目标273.28，持久性263.75；LSTM微调277.02。反向LSTM微调273.34局部优于原GRU微调277.45，但它在验证并未胜过Ridge合并；按既定验证选择的Ridge开发MAE为355.44，比持久性278.78退化27.50%。全部结果保留，不调整线性损失、正则或合并权重追结果。','',
        '## 固定设计','',
        '比较持久性、Ridge、HistGB、原GRU和参数量接近的LSTM。所有模型使用同一四次历史、六信号及真实相对时间；表格模型只展平为28列。源训练/验证5000/800，目标训练/验证/开发100/1000/3000。所有模型预测同一标准化log1p扭矩增量，使用相同逆变换及非负约束；未来零值全部保留。源冻结模型也使用目标100训练样本确定的共同归一化，不能称零目标标签模型。','',
        'LSTM为7→21单层、21→32→1预测头，共3257参数；GRU为3209参数，相差48（1.50%）。源与目标阶段完整复用原GRU的损失、学习率、批次及早停规则，五种子42—46。源模型冻结、仅目标训练和源预训练微调分别报告。原GRU复用上一轮MAE目标选点版本，不混入早期SmoothL1目标选点成绩。','',
        'Ridge固定alpha=1、平方损失；HistGB固定绝对误差损失、7叶、最小叶10、学习率0.1和L2=0.1。两者在同一标准化增量空间拟合，损失不等同于神经目标阶段的原单位MAE；输入、标签预算与最终指标一致，不声称计算量或算法内损失完全相同。HistGB只沿一条固定轨迹计算60/100轮，并按源/目标验证原单位MAE和10/15轮耐心选择预测前缀。Ridge没有超参搜索。','',
        '统计模型分别训练仅目标、仅源、源/目标等域权重合并版本。合并使用5100窗，源与目标总权重各一半，目标仍只有100标签；它是数据合并，不是参数迁移。统计模型不抽样，分别只拟合一次，不将相同确定性模型重复五次伪装种子证据。未安装XGBoost，本轮不包含或声称复现XGBoost/CatBoost及文献专用架构。','',
        '## 整体结果','',
        '神经表格为五种子指标均值，非集成预测；统计模型和持久性各单次结果。原单位尚未经认证。','',
        '| 方向 | 模型 | 训练方式 | 重复数 | 验证MAE | 开发MAE | 开发RMSE | 相对持久性降低 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for direction in DIRECTIONS:
        q=s[s.direction.eq(direction)&s.regime.eq('all')]
        for (name,stage),row in q.groupby(['model','stage']):
            x=row.set_index('group');v=x.loc['target_validation'];d=x.loc['target_evaluation']
            text.append(f'| {direction} | {name} | {stage} | {int(d.runs)} | {v.MAE:.2f} | {d.MAE:.2f} | {d.RMSE:.2f} | {d.skill_percent:.2f}% |')
    text+=['','![固定主流基线比较](figures/benchmark_mae.png)','',
        '## 按验证选出的模型','',
        '先按验证平均MAE固定算法/训练方式，再在神经模型内按验证选择单种子；开发结果仅用于报告。此选择仍使用已暴露验证期，不构成可认证部署优越性或独立验收。','']
    for r in selections:
        text.append(f'- {r["direction"]}：{r["model"]}/{r["stage"]}；验证MAE {r["validation_MAE"]:.2f}，开发种子均值 {r["development_MAE_seed_mean"]:.2f}；验证选定种子 {r["single_validation_selected_seed"]} 的开发MAE {r["single_development_MAE"]:.2f}。统计模型种子−1表示单次确定性拟合。')
    text+=['','## 配对误差及稳定性','',
        'comparisons.csv提供每个方法相对原GRU微调的日块配对区间和逐月胜负。神经误差先按种子平均，再按实际查询日重采样1000次；不是把五种子当独立设备。monthly_summary.csv、summary.csv保存月份和四类历史工况及未来零值误差，不能依据未来零值选择输入或门控。','',
        'R²可能主要反映当前扭矩已解释的方差，必须同时看持久性MAE与增量收益，不能仅据较高R²声称控制可用。回放日期固定为查询数最多日（并列最早），不按模型收益挑图。','',
        '![逐月误差](figures/monthly_mae.png)','',
        '![按验证选择的单模型固定日回放](figures/validation_selected_replay.png)','',
        '## 核验与计数','',
        '新增30次LSTM神经拟合（源10、仅目标10、微调10）和12次统计拟合，原GRU复用30个预测检查点。作为一轮固定基线补齐，历史由23轮621次更新为24轮651次神经拟合。统计拟合单列，不计神经训练。74个预测产物、296,000条逐窗预测重放通过；核对原队列/输入/零值、LSTM早停、Ridge加权正规方程、HistGB选择前缀和冻结权重。','',
        '旧原始数据、模型、工况负结果及冻结验收门禁保持不变。未新增候选机制，没有独立验收评分。该基线补齐不触发新的结构搜索。','',
        '## 复现','',
        '```powershell','python analysis/prediction_benchmarks.py prepare',
        'python -u analysis/prediction_benchmarks.py train',
        'python -u analysis/verify_prediction_benchmarks.py',
        'python analysis/plot_prediction_benchmarks.py','```','',
        '已有完成记录时训练入口直接退出，完整产物可通过核验脚本重放。论文近邻和贡献边界见同目录literature_review.md，论文证据映射见paper_evidence.md。']
    (DEST/'同协议主流预测基线报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
