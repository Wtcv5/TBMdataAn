"""Check source-before-target chronology from capacity indexes, without fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'analysis/outputs/data_capacity_v1'
MACHINES=['TBM5','TBM6','TBM8','TBM9','TBM10']


def main():
    rows=[];prefixes=[]
    for mode in ['core4','commands6']:
        for horizon in [20,30]:
            data={m:pd.read_csv(DEST/f'{m}_{mode}_{horizon}s_windows.csv',parse_dates=['history_start','query_time','label_time']) for m in MACHINES}
            for target,t in data.items():
                if len(t)<3000:continue
                origin=t.history_start.iloc[0]
                pool=t.iloc[:1000];validation=t.iloc[1000:2000];evaluation=t.iloc[2000:]
                for source,s in data.items():
                    if source==target:continue
                    previous=s[s.label_time.lt(origin)];days=np.sort(previous.day.unique())
                    split=days[int(len(days)*.8)] if len(days) else None
                    train=previous[previous.day.lt(split)] if split else previous
                    val=previous[previous.day.ge(split)] if split else previous
                    sufficient=len(train)>=5000 and len(val)>=800
                    rows.append(dict(source=source,target=target,mode=mode,horizon_seconds=horizon,
                        target_first_history=str(origin),source_windows_mature_before_target_start=len(previous),
                        source_train=len(train),source_validation=len(val),source_ready_before_target_start=sufficient,
                        target_nested_training_pool=len(pool),target_validation=len(validation),target_development=len(evaluation),
                        deployment_after_validation_label=str(validation.label_time.max()),
                        evaluation_first_history=str(evaluation.history_start.min()),
                        has_certified_independent_data=False,
                        qualification='Retrospective new-task development;old raw data and baseline exposure retained'))
                for budget in [100,500,1000]:
                    selected=t.iloc[:budget]
                    prefixes.append(dict(target=target,mode=mode,horizon_seconds=horizon,budget=budget,
                        training_labels=budget,extra_validation_labels=1000,known_information_labels=budget+1000,
                        first_history=str(origin),train_last_label=str(selected.label_time.max()),
                        common_validation_last_label=str(validation.label_time.max()),
                        train_calendar_days=float((selected.label_time.max()-origin).total_seconds()/86400),
                        deployment_calendar_days=float((validation.label_time.max()-origin).total_seconds()/86400),
                        note='Allbudgets share validation rows1001..2000 and evaluation rows2001..;not immediate deployment at100labels.'))
    c=pd.DataFrame(rows);c.to_csv(DEST/'coldstart_feasibility.csv',index=False)
    pd.DataFrame(prefixes).to_csv(DEST/'coldstart_budget_calendar.csv',index=False)
    text=['# 可执行的数据扩展路径','',
        '日期：2026-11-02。只基于数据字段、质量、窗口量与成熟时间制定下一步；不使用预测误差挑任务，没有新增训练。','',
        '**现有数据足以继续开发研究。** 可优先开展TBM5/6共同实测输入的候选双洞任务，并以TBM8补充不同设备的设定量迁移开发验证。它们不能被重新命名为从未暴露的独立测试。','',
        '## 路径A：TBM5↔TBM6候选双洞开发任务','',
        '两设备核心20秒非重叠窗口分别38,884和27,659。时间驱动的候选切分显示，两方向均能满足5000/800源、100/500/1000目标训练及至少1000验证／开发的预算。可将共同输入预先固定为F/T/n/v与真实过去时间，沿用同一工况定义进行完整对照；不伪造不存在的两项设定量。','',
        '原GRU换为五输入后应为3065参数，100参数修正头合计3165，这是新数据口径的开发任务，旧七输入实验的正负结论保留。目录提示同工程左右线，但先行顺序及空间关系未外部认证；不主张对应地层知识。','',
        '两设备启动日期接近；目标第一条合格历史前，彼此的源窗远不足5000，因此不能把这种后期少标签适配包装成“后行洞启动前已有充分先行洞数据”。可表述为固定预测起点之前已成熟源历史下的少样本适配。','',
        '## 路径B：TBM9/10→TBM8的设备启动期开发验证','',
        'TBM8有20,993个包含实测四信号及两设定量的非重叠20秒窗。下表进一步要求源数据全部早于TBM8第一条合格历史，而不只是早于目标验证，检验是否有更真实的源先成熟条件。','',
        '| 源→目标 | 模式 | 时域 | 目标启动前源窗 | 源训/验 | 源预算足够 |','| --- | --- | ---: | ---: | --- | --- |']
    for r in c[c.target.eq('TBM8')&c.source.isin(['TBM9','TBM10'])].itertuples():
        text.append(f'| {r.source}→{r.target} | {r.mode} | {r.horizon_seconds}s | {r.source_windows_mature_before_target_start:,} | {r.source_train}/{r.source_validation} | {r.source_ready_before_target_start} |')
    text+=['',
        '此任务可保留旧七输入字段定义，但仍需按新目标训练归一化、成熟时间及固定协议准备，不能直接将TBM9目标检查点当作TBM8公平基线。TBM8工程归属未确认，写成跨设备开发验证，不能称新独立工程或已认证双洞。','',
        '## 时间成本与公平验证','',
        '前缀100/500/1000个训练标签按成熟时间顺序取得；三预算共用第1001–2000个窗口作验证，第2001个以后作开发评价。这样输入／标签观测区间互不重叠，且不因预算改变开发队列。100预算实际使用100训练加1000验证标签，模型能开始回放的时间取决于共同验证标签成熟，而不是第100个标签出现的时刻。','',
        'TBM8虽有大量有效记录，但只覆盖43个实际运行日且跨越较长采样缺口；最早100个合格20秒窗跨约48.37个日历日，不能声称是连续100步或几小时启动数据。所有预算的训练和部署等待时间见coldstart_budget_calendar.csv，不通过填补未观测时段制造连续数据。','',
        '## 固定下一步边界','',
        '先冻结新任务的数据角色、共同输入、主方向、成熟时间与完整对照，再执行模型比较；不在原TBM9/10开发集上重调头数、阈值或损失。完整2×2及同源骨干保留／重置／错配工况头规范继续适用，但应另建新任务协议和输出目录，不能冒用独立复核规程的“新批次”状态。','',
        '完整主流基线、普通迁移和工况候选都应报告；新任务也可能得到负结果。若要改变预测时域，20秒为预先主任务，30秒只作为预列的不同终点，不能按成绩二选一。','',
        '本次容量核查已经准备了逐窗口索引和单独的数据缓存，可直接用于下一步严格构造新任务。模型尚未训练，当前没有新的精度或有效性声明；历史累计仍为24轮651次。']
    (DEST/'可执行的数据扩展路径.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(c[c.target.eq('TBM8')&c.source.isin(['TBM9','TBM10'])&c['mode'].eq('commands6')&c.horizon_seconds.eq(20)].to_string(index=False))


if __name__=='__main__':main()
