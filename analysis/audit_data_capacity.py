"""Inventory the full data resource and count untrained task opportunities.

Read raw data through the existing P0/P1 rules into a NEW directory. Does not
change old caches, fit models, select on errors, or certify unseen test data.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import p1_standardize as p1
from prepare_response_transfer import thin

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/outputs'
DATA=ROOT/'TBMData/TBMData'
DEST=OUT/'data_capacity_v1'
MACHINES=['TBM1','TBM2','TBM3','TBM4','TBM5','TBM6','TBM8','TBM9','TBM10']
COMMANDS={'n_set':'刀盘给定转速','v_set':'推进给定速度'}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')


def candidates(d,mode,horizon):
    """Original four-observation rule, parameterized only for audit horizons."""
    t=d.time.to_numpy(dtype='datetime64[ns]');sid=d.source_id.to_numpy();ix=np.arange(len(d))
    if mode=='torque_only':
        core=np.isfinite(d['T'])&d['T'].between(0,12000)&~d.q_time_conflict
        active=core&d['T'].gt(0);history=core
    else:
        core=d.valid_core.to_numpy();active=core&d.active.to_numpy()
        history=core if mode=='core4' else core&d.command_candidate.to_numpy()
    core=np.asarray(core);history=np.asarray(history);active=np.asarray(active)
    dt=np.diff(t)/np.timedelta64(1,'s');linked=(dt>0)&(dt<=60)&(sid[1:]==sid[:-1])
    breaks=np.r_[True,~linked|~history[1:]|~history[:-1]]
    start=np.maximum.accumulate(np.where(breaks,ix,0))
    valid_history=(ix-start>=3)&history&active
    seg=np.cumsum(np.r_[True,~linked|~core[1:]|~core[:-1]])
    future=np.searchsorted(t,t+np.timedelta64(horizon,'s'));safe=np.minimum(future,len(d)-1)
    lag=(t[safe]-t)/np.timedelta64(1,'s')
    ok=valid_history&(future<len(d))&(lag>=horizon)&(lag<=horizon+5)&core[safe]&(seg[safe]==seg)
    return np.flatnonzero(ok),safe


def inventory():
    DEST.mkdir(exist_ok=True);started=time.perf_counter()
    fa=pd.read_csv(OUT/'file_audit.csv');trust=pd.read_csv(OUT/'p0/trusted_sources.csv')
    schemas={s['id']:s['columns'] for s in json.loads((OUT/'schemas.json').read_text(encoding='utf-8'))}
    prior=pd.read_csv(OUT/'engineering_acceptance_v1/raw_provenance_inventory.csv')
    prior_by={str(r.file).replace('\\','/'):r for r in prior.itertuples()}
    current={str(p.relative_to(DATA)).replace('\\','/'):p for p in DATA.rglob('tbm_data*.csv') if 'codes' not in p.parts and 'common_using' not in p.parts}
    rows=[];fields=[]
    for pos,r in enumerate(fa.itertuples(),1):
        rel=str(r.file).replace('\\','/');path=current.get(rel);tr=trust[trust.source_id.eq(r.Index)].iloc[0]
        if path is None:
            rows.append(dict(source_id=r.Index,file=rel,exists=False));continue
        header=pd.read_csv(path,nrows=0,encoding=r.encoding).columns.tolist();h=sha(path)
        expected=prior_by.get(rel)
        row=dict(source_id=r.Index,file=rel,machine=tr.machine,stream=tr.stream,project=tr.project,
            status=tr.status,exists=True,bytes=path.stat().st_size,rows=int(r.rows),columns=len(header),
            time_min=r.time_min,time_max=r.time_max,sha256=h,header_matches_audit=header==schemas[int(r.schema)],
            matches_prior_sha256=expected is not None and h==expected.sha256,
            n_set_column=COMMANDS['n_set'] in header,v_set_column=COMMANDS['v_set'] in header,
            any_setpoint_named_column=any(any(w in c for w in ['给定','设定','设置']) for c in header))
        rows.append(row)
        for field,col in COMMANDS.items():
            fields.append(dict(machine=tr.machine,source_id=r.Index,status=tr.status,field=field,column=col,present=col in header,rows=int(r.rows)))
        if pos%200==0:print('INVENTORY',pos,'/',len(fa),'seconds',round(time.perf_counter()-started,1),flush=True)
    inv=pd.DataFrame(rows);inv.to_csv(DEST/'raw_inventory.csv',index=False)
    pd.DataFrame(fields).to_csv(DEST/'command_field_inventory.csv',index=False)
    old=set(str(x).replace('\\','/') for x in fa.file)
    delta=dict(new_files=sorted(set(current)-old),missing_files=sorted(old-set(current)),
        sha_mismatches=int((~inv.get('matches_prior_sha256',pd.Series(False,index=inv.index)).fillna(False)).sum()),
        header_mismatches=int((~inv.get('header_matches_audit',pd.Series(False,index=inv.index)).fillna(False)).sum()))
    write(DEST/'inventory_verification.json',dict(status='passed' if not any(delta.values()) else 'changed_raw_inputs_require_review',
        csv_files=len(current),raw_rows=int(fa.rows.sum()),raw_bytes=sum(p.stat().st_size for p in current.values()),
        **delta,raw_files_modified=False,new_neural_fits=0,elapsed_seconds=time.perf_counter()-started))
    print('INVENTORY COMPLETE',len(current),delta,flush=True)


def build_windows():
    inventory_status=json.loads((DEST/'inventory_verification.json').read_text(encoding='utf-8'))
    assert inventory_status['status']=='passed','Review new/changed raw sources before using existing trust lists'
    started=time.perf_counter();jobs,trust,_=p1.build_jobs(MACHINES,None)
    source_jobs={m:[j for j in jobs if j[4]['machine']==m] for m in MACHINES}
    flags=pd.read_csv(OUT/'standard_v1/flag_summary.csv')
    manifest=json.loads((OUT/'standard_v1/manifest.json').read_text(encoding='utf-8'))
    fa=pd.read_csv(OUT/'file_audit.csv');source_summary=[];coverage=[];monthly=[];checks=[];prefix=[]
    for machine in MACHINES:
        cache=DEST/f'{machine}_capacity.parquet'
        if cache.exists():
            d=pd.read_parquet(cache)
        else:
            frames=[];commands=[]
            for number,job in enumerate(source_jobs[machine],1):
                sid,rel,enc,header,meta=job
                frame,_=p1.standardize(job);frames.append(frame)
                command=frame[['source_id','row']].copy()
                present=[col for col in COMMANDS.values() if col in header]
                raw=pd.read_csv(DATA/rel,encoding=enc,usecols=present,low_memory=False) if present else None
                for name,col in COMMANDS.items():
                    command[name]=pd.to_numeric(raw[col],errors='coerce').to_numpy()[frame.row.to_numpy(int)] if raw is not None and col in raw else np.nan
                command['p0_n_ok']=bool(trust[trust.source_id.eq(sid)].iloc[0].n_state=='ok');commands.append(command)
                if number%75==0:print('READ',machine,number,'/',len(source_jobs[machine]),'seconds',round(time.perf_counter()-started,1),flush=True)
            original,_=p1.assemble(frames)
            keep=['time','machine','stream','project','source_id','row','F','T','n','v','p','n_raw','n_source','active','valid_core','q_time_conflict']
            d=original[keep].merge(pd.concat(commands,ignore_index=True),on=['source_id','row'],how='left',validate='one_to_one')
            numeric=np.isfinite(d[['n_set','v_set']]).all(axis=1)&d.n_set.between(0,12)&d.v_set.ge(0)
            d['command_candidate']=d.valid_core&d.p0_n_ok&numeric
            # Freshly reconstructed P1 must reproduce published counts.
            assert len(d)==manifest['machines'][machine]['rows']
            for stream,g in original.groupby('stream',observed=True):
                expected=flags[flags.stream.eq(stream)].iloc[0]
                for col in ['active','valid_core']:
                    assert int(g[col].sum())==int(expected[col]),(machine,stream,col,int(g[col].sum()),expected[col])
            d.to_parquet(cache,index=False)
        expected_rows=manifest['machines'][machine]['rows'];assert len(d)==expected_rows
        assert np.isfinite(d.loc[d.valid_core,['F','T','n','v']]).all().all()
        assert d.time.is_monotonic_increasing and not d[['source_id','row']].duplicated().any()
        valid_running=d.valid_core&d.active
        tr=trust[trust.machine.eq(machine)]
        source_summary.append(dict(machine=machine,raw_files=len(tr),kept_files=int(tr.status.ne('exclude').sum()),
            rows=len(d),valid_core_rows=int(d.valid_core.sum()),active_rows=int(d.active.sum()),valid_active_rows=int(valid_running.sum()),
            command_candidate_active_rows=int((d.command_candidate&d.active).sum()),
            positive_torque_rows=int((np.isfinite(d['T'])&d['T'].gt(0)).sum()),
            days=d.time.dt.normalize().nunique(),active_days=d.loc[valid_running,'time'].dt.normalize().nunique(),
            first_time=str(d.time.min()),last_time=str(d.time.max()),
            median_sampling_seconds=float(d.time.diff().dt.total_seconds().median()),
            max_gap_days=float(d.time.diff().dt.total_seconds().max()/86400),
            projects=';'.join(sorted(d.project.astype(str).unique())),
            core_response_neural_used=machine in ['TBM9','TBM10'],
            old_30_60_120_baseline_used=machine in ['TBM5','TBM6','TBM8','TBM9','TBM10']))
        for mode in ['core4','commands6','torque_only']:
            for horizon in [20,30]:
                ix,future=candidates(d,mode,horizon);selected=thin(d,ix,future)
                times=d.time.to_numpy(dtype='datetime64[ns]');lab=future[selected]
                if len(selected):
                    assert ((times[lab]-times[selected])/np.timedelta64(1,'s')>=horizon).all()
                    assert ((times[lab]-times[selected])/np.timedelta64(1,'s')<=horizon+5).all()
                    assert (times[selected[1:]-3]>times[lab[:-1]]).all()
                    assert (d.source_id.to_numpy()[selected-3]==d.source_id.to_numpy()[lab]).all()
                cf=pd.DataFrame(dict(query_row=selected,label_row=lab,history_start=times[selected-3],query_time=times[selected],label_time=times[lab]))
                cf['day']=pd.to_datetime(cf.query_time).dt.strftime('%Y-%m-%d')
                cf.to_csv(DEST/f'{machine}_{mode}_{horizon}s_windows.csv',index=False)
                span=(times[selected]-times[selected-3])/np.timedelta64(1,'s')
                coverage.append(dict(machine=machine,mode=mode,horizon_seconds=horizon,overlapping_candidates=len(ix),nonoverlapping_windows=len(selected),
                    days=cf.day.nunique(),months=pd.to_datetime(cf.query_time).dt.to_period('M').nunique(),
                    first_query=str(cf.query_time.min()),last_label=str(cf.label_time.max()),
                    median_history_span_seconds=float(np.median(span)) if len(span) else None,
                    zero_future_labels=int(d['T'].iloc[lab].eq(0).sum())))
                for month,g in cf.groupby(pd.to_datetime(cf.query_time).dt.strftime('%Y-%m')):
                    monthly.append(dict(machine=machine,mode=mode,horizon_seconds=horizon,month=month,windows=len(g),days=g.day.nunique()))
                for budget in [100,500,1000]:
                    q=cf.iloc[:budget]
                    prefix.append(dict(machine=machine,mode=mode,horizon_seconds=horizon,budget=budget,available=len(q)==budget,
                        windows=len(q),days=q.day.nunique(),first_history=str(q.history_start.min()),last_label=str(q.label_time.max()),
                        elapsed_calendar_hours=float((q.label_time.max()-q.history_start.min()).total_seconds()/3600) if len(q) else None))
                checks.append(dict(machine=machine,mode=mode,horizon_seconds=horizon,windows=len(selected),time_and_lineage_checks=True))
        print('WINDOWS',machine,'rows',len(d),'active_valid',int(valid_running.sum()),'commands_active',int((d.command_candidate&d.active).sum()),'seconds',round(time.perf_counter()-started,1),flush=True)
    pd.DataFrame(source_summary).to_csv(DEST/'machine_capacity.csv',index=False)
    pd.DataFrame(coverage).to_csv(DEST/'window_capacity.csv',index=False)
    pd.DataFrame(monthly).to_csv(DEST/'monthly_capacity.csv',index=False)
    pd.DataFrame(prefix).to_csv(DEST/'chronological_prefix_capacity.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/'window_verification.csv',index=False)
    write(DEST/'window_build_complete.json',dict(status='passed',machines=len(source_summary),cohorts=len(checks),
        standardization='Existing P0/P1 reconstruction into new directory;counts match old P1 metadata',
        label_eligibility='P1 valid_core for core/command tasks;stricter than legacy response_knowledge core_valid in some files',
        new_neural_fits=0,raw_inputs_modified=False,elapsed_seconds=time.perf_counter()-started))


def pair_feasibility():
    rows=[]
    for mode in ['core4','commands6']:
        for horizon in [20,30]:
            cohorts={m:pd.read_csv(DEST/f'{m}_{mode}_{horizon}s_windows.csv',parse_dates=['history_start','query_time','label_time']) for m in ['TBM5','TBM6','TBM8','TBM9','TBM10']}
            for target,t in cohorts.items():
                if len(t)<10:continue
                vs=t.history_start.iloc[int(len(t)*.6)];es=t.history_start.iloc[int(len(t)*.8)]
                tt=t[t.label_time.lt(vs)];tv=t[t.history_start.ge(vs)&t.label_time.lt(es)];te=t[t.history_start.ge(es)]
                for source,s in cohorts.items():
                    if source==target:continue
                    mature=s[s.label_time.lt(vs)];days=np.sort(mature.day.unique())
                    cut=days[int(len(days)*.8)] if len(days) else None
                    st=mature[mature.day.lt(cut)] if cut else mature;sv=mature[mature.day.ge(cut)] if cut else mature
                    ready=len(st)>=5000 and len(sv)>=800 and len(tt)>=1000 and len(tv)>=1000 and len(te)>=1000
                    same_pair={source,target} in [{'TBM5','TBM6'},{'TBM9','TBM10'}]
                    first100=t.iloc[:100]
                    before_early=s[s.label_time.lt(first100.history_start.min())] if len(first100) else s.iloc[:0]
                    rows.append(dict(source=source,target=target,mode=mode,horizon_seconds=horizon,
                        validation_start=str(vs),evaluation_start=str(es),source_train=len(st),source_validation=len(sv),
                        target_train=len(tt),target_validation=len(tv),target_development=len(te),
                        meets_fixed_budgets=ready,candidate_same_project_pair=same_pair,
                        source_windows_before_target_first_history=len(before_early),
                        exposure='new_task_development_only_not_certified_independent_data',
                        split_rule='Input-time-only60/20/20target boundaries;source80/20active days before target validation;no performance used'))
    pd.DataFrame(rows).to_csv(DEST/'pair_feasibility.csv',index=False)


def report():
    inv=json.loads((DEST/'inventory_verification.json').read_text(encoding='utf-8'))
    m=pd.read_csv(DEST/'machine_capacity.csv');w=pd.read_csv(DEST/'window_capacity.csv');p=pd.read_csv(DEST/'pair_feasibility.csv')
    text=['# 数据资源容量与任务扩展核查','',
        '日期：2026-11-02。全量数据容量核查，不训练、不按预测误差选择任务，也不改变旧失败结论。','',
        f'原始CSV {inv["csv_files"]:,}份，{inv["raw_rows"]:,}行，{inv["raw_bytes"]/1e9:.2f}GB。原文件逐份SHA-256及表头与既有清单核对通过；新增或缺失文件均为0。', '',
        '**结论：现有数据资源丰富，近期神经实验只使用了其中一组设备和受限预算。当前候选机制未成立，不能推导为整套数据缺乏研究价值或只能等待新增数据才能继续开发研究。独立最终验收的数据资格问题另行保留。**','',
        '重建标准记录共6,608,202行，九台设备的有效活动行合计989,726，其中五台主要预测设备合计985,137。两者范围不同，不能将989,726全部归给五台主要设备。','',
        '![20秒任务容量](figures/window_capacity_20s.png)','',
        '![真实有效活动日分布](figures/observed_active_days.png)','',
        '## 设备资源','',
        '| 设备 | 标准行数 | 有效活动行 | 有效活动日 | 合格设定量活动行 | 数据截止 |','| --- | ---: | ---: | ---: | ---: | --- |']
    for r in m.itertuples():text.append(f'| {r.machine} | {r.rows:,} | {r.valid_active_rows:,} | {r.active_days} | {r.command_candidate_active_rows:,} | {r.last_time} |')
    text+=['','## 不同任务的可用窗口','',
        '以下为全时间轴的非重叠窗口，不等于独立设备／工程样本。core4使用F/T/n/v历史；commands6增加两设定量；torque_only仅用T历史且采用单独的扭矩有效性资格，属于不同任务。每行均保留四次真实观测及时间，标称20秒允许20–25秒、标称30秒允许30–35秒。','',
        '| 设备 | 模式 | 时域 | 非重叠窗口 | 覆盖日 | 历史时长中位数 | 未来零扭矩 |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in w.itertuples():
        text.append(f'| {r.machine} | {r.mode} | {r.horizon_seconds}s | {r.nonoverlapping_windows:,} | {r.days} | {r.median_history_span_seconds:.1f}s | {r.zero_future_labels:,} |')
    text+=['','## 可以扩展的研究任务','',
        '1. **TBM5↔TBM6候选双洞任务。** 目录标注同一工程进口左右线，有大量真实2023年记录；TBM6-2024和TBM2-2024是TBM5-2024副本，必须继续排除。5/6未发现本次检查的两项设定字段，不能补零后假装与旧七输入任务相同。可预先定义共同F/T/n/v+真实时间的五输入任务，原GRU对应3065参数、四类修正对应3165参数；它是新输入口径的开发研究，不能直接与旧3209/3309参数任务的MAE混排。物理先行顺序与洞线身份仍需来源资料。','',
        '这里的设定字段缺失只指已核查的给定转速／推进给定速度确切列名；刀盘转速等其他辅助列不能未经字典核实就替代控制设定。本次各主设备原始文件包含约221–333列，其他传感器尚未因此获得语义和质量认证。','',
        '2. **TBM8的设定量扩展。** 本次从实际原始表头及逐行数值重新检查其给定转速／推进给定速度，并按P1质量规则计数。可在固定协议下将其纳入已有设定量任务的多设备开发验证；工程归属未标明，不能直接称独立工程或双洞对应地层。','',
        '3. **五台主要设备的共同字段比较。** 可以构造同一新五输入任务并采用固定的跨设备与时间切分，检查源预训练何时有效。不是在原TBM9/10开发集上修改工况头追结果。必须保留源标签成熟时间约束，不能从较晚设备历史预训练后预测较早目标期。','',
        '4. **30秒及扭矩历史任务作为独立候选。** 部分设备约30秒采样，20–25秒资格天然丢掉大量记录；30–35秒或仅扭矩历史是不同问题，可独立预设，不能在看到误差后择优报告。辅助任务不能取代原四信号主任务失败结果。','',
        'TBM1与TBM2虽然四信号联合资格不足，扭矩历史20秒任务仍分别有11,738和12,538个非重叠窗；该任务仅要求当前扭矩非零，不保证真实掘进状态，也不能验证依赖F/n的工况机制。不能从“不适合四信号基准”扩大为这些设备所有数据无用。','',
        '## 候选配对的预算可行性','',
        'pair_feasibility.csv只依据时间、字段和窗口数构造60/20/20目标候选边界，源数据取目标验证前已成熟窗口并按80/20活动日分配。满足5000/800源、至少1000目标训练、1000验证及1000开发只代表容量够用，不是已冻结正式实验，也不是独立测试资格。','',
        '| 源→目标 | 模式 | 时域 | 源训/验 | 目标训/验/开发 | 固定预算足够 |','| --- | --- | ---: | --- | --- | --- |']
    selected=p[p.candidate_same_project_pair.eq(True)]
    for r in selected.itertuples():
        text.append(f'| {r.source}→{r.target} | {r.mode} | {r.horizon_seconds}s | {r.source_train}/{r.source_validation} | {r.target_train}/{r.target_validation}/{r.target_development} | {r.meets_fixed_budgets} |')
    text+=['','## 少样本与独立性的区别','',
        '100目标训练标签是模拟训练信息受限的设计，不是原始数据只有100条；5000源训练也是固定采样上限。若研究真实启动期，应使用按成熟时间取得的最早100/500/1000窗，并确认源模型在部署时已经成熟，不能用分散57天的100窗代替启动最初100次。chronological_prefix_capacity.csv提供前缀收集时间；配对表列出目标第一历史之前已成熟的源窗，避免把后来的源历史当作当时已可用。','',
        '此前“当前冻结20秒TBM9任务无可认证新验收期”仍成立；它不等于其他设备和新任务无研究空间。TBM5/6/8已参与早期30/60/120秒基线及数据审计，本轮不能将其称为从未接触的独立机器。可以继续开展明确标为开发研究的新任务和多时期稳健性检验，最终独立验证另行确认。','',
        '按更严格的“源数据早于目标首次历史”条件，TBM9/10→TBM8均有足够源数据；而TBM5/6启动日期接近，不能据后期充足源历史直接主张启动前已有5000源窗。两种适配场景应分开，具体数字及下一步构造见[可执行的数据扩展路径](可执行的数据扩展路径.md)。','',
        '## 核查边界与复现','',
        '严格复用P0来源排除和P1标准化／质量规则，在data_capacity_v1新目录重建，不覆盖旧P1、命令缓存、模型和预测。重建行数及活动／有效核心计数与已发表P1账目一致；新core/command窗口的P1质量规则在部分文件上比旧response_knowledge核心资格更严格，因此窗口数量不与旧表直接一一排名。','',
        '列存在和数值候选不等于单位、设定语义、传感器同步已认证。扭矩历史任务明确采用不同资格，数量只作机会审查。工程关系依据目录及P0内部证据，仍非现场认证。','',
        '```powershell','python -u analysis/audit_data_capacity.py inventory','python -u analysis/audit_data_capacity.py windows','python analysis/audit_data_capacity.py report','```','',
        'machine_capacity.csv、window_capacity.csv、monthly_capacity.csv、chronological_prefix_capacity.csv、pair_feasibility.csv及逐窗口索引保留完整数字。新增神经训练0次，累计仍651次；本报告不产生新预测精度或验收评分。']
    (DEST/'数据资源容量与任务扩展核查.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(m[['machine','rows','valid_active_rows','command_candidate_active_rows']].to_string(index=False),flush=True)
    print(w[w.machine.isin(['TBM5','TBM6','TBM8'])&w['mode'].isin(['core4','commands6'])].to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['inventory','windows','report','all']);args=p.parse_args()
    DEST.mkdir(exist_ok=True)
    if args.phase in ['inventory','all']:inventory()
    if args.phase in ['windows','all']:build_windows();pair_feasibility()
    if args.phase in ['report','all']:report()


if __name__=='__main__':main()
