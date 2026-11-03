# TBM数据审计与初始预测基线

2026-11-03 的当前交付、独立推理入口、环境快照、完整证据归档与隔离复现步骤见 [规范交付说明](../releases/2026-11-03/README.md)。当前结论以 `outputs/建模进展与当前结论 改.md` 为准。

## 当前建模进展（2026-11-02）

2026-11-03按用户“小幅提升即可”的目标更新研究取舍：保留TBM6→TBM5、100训练标签下的工况感知源预训练模型。开发MAE相对普通迁移改善1.58%、相对持久性改善1.52%，详见[小幅收益保留决定](outputs/engineering_retention_20261103/小幅收益保留决定.md)。收益限当前场景；旧预设检验及其他方向／预算结果保留。本次未重训，累计1041次。

最新完成[TBM5/6五输入完整实验](outputs/twin56_regime_v1/TBM5与TBM6工况迁移完整实验报告.md)：完整2×2、同骨干工况头消融、容量对照和主流基线覆盖双向100/500/1000预算。新增390神经拟合及28统计拟合，神经累计1041次。主方向未支持完整论点，反向100预算有局部源头知识线索，预测等于未更新的联合源模型；完整正负结果保留。

```powershell
python analysis/twin56_experiment.py prepare  # 首次冻结，拒绝覆盖
python -u analysis/twin56_experiment.py train # 已完成时退出，不重训
python -u analysis/verify_twin56_experiment.py
python analysis/plot_twin56_experiment.py
python analysis/test_twin56_mechanisms.py
```

另项[TBM8源先成熟扩展](outputs/tbm8_extension_v1/TBM8源先成熟扩展数据说明.md)只完成数据准备与核验，未训练或生成精度。入口为`prepare_tbm8_extension.py`和`verify_tbm8_extension.py`；它不是五输入套件或独立验收。

最新完成[全量数据容量核查](outputs/data_capacity_v1/数据资源容量与任务扩展核查.md)：全量1,531份CSV哈希及表头复核一致，重建9台6,608,202行；TBM5/6/8分别有38,884／27,659／20,993个四信号20秒非重叠窗口，TBM8两设定量数值候选完整。[数据扩展路径](outputs/data_capacity_v1/可执行的数据扩展路径.md)明确候选TBM5/6双洞开发及TBM9/10→TBM8源先成熟任务。现有数据可继续开发研究，独立验收资格另行处理；本轮未训练。

```powershell
python -u analysis/audit_data_capacity.py all
python analysis/audit_capacity_coldstart.py
python -u analysis/verify_data_capacity.py
python analysis/plot_data_capacity.py
```

重建只写`outputs/data_capacity_v1`，不覆盖旧标准数据或模型；已有容量缓存会复用。54个队列按9台设备、三种不同输入任务和两种时域保存，不能将跨队列窗口总数当作独立样本数。

新增[工况迁移GRU证据补全规程](outputs/regime_evidence_spec_v1/工况迁移GRU证据补全规程.md)，将缺失2×2对照、同骨干工况头消融、嵌套预算与独立复核要求写成机器规程和登记格式。它是尚未执行的规范补齐，当前工况候选关闭状态及651次神经训练计数不变。

```powershell
python analysis/validate_regime_evidence_spec.py --output analysis/outputs/regime_evidence_spec_v1/spec_validation.json
python analysis/test_regime_evidence_spec.py
```

规范与实际数据／模型登记分别检查；空模板未就绪是预期结果，不能当作独立证据通过。实际登记格式及返回码见[登记与检查说明](outputs/regime_evidence_spec_v1/登记与检查说明.md)。

最新补齐[同协议主流预测基线](outputs/prediction_benchmarks_v1/同协议主流预测基线报告.md)：Ridge、HistGB、3257参数LSTM与原GRU/持久性在相同双向窗口和预算下比较；完成30次新神经拟合及12次统计拟合，神经累计651次。当前结果没有双向稳定赢家，反向验证选择存在明显后期退化。论文近邻与证据见同目录`literature_review.md`、`paper_evidence.md`。

```powershell
python analysis/prediction_benchmarks.py prepare  # 首次冻结，拒绝覆盖
python -u analysis/prediction_benchmarks.py train # 已完成时直接退出
python -u analysis/verify_prediction_benchmarks.py
python analysis/plot_prediction_benchmarks.py
```

研究已推进到双洞20–25秒扭矩预测。当前结论见[建模进展与当前结论 改](outputs/建模进展与当前结论%20改.md)；最新[工况感知固定实验报告](outputs/regime_prediction_v1/工况感知预测固定实验报告.md)完成双向五种子、100次新拟合及110个预测检查点回放。工况修正头未取得一致独立收益，当前候选关闭；原有迁移收益与失败结果均保留。已有数据仍属于开发证据。

本轮依赖既有`power_transport_v1`双向数据、`response_knowledge_v1`命令缓存和原始源GRU检查点；并非仅从P3数据即可直接启动。首次准备、训练、独立核验及绘图入口：

```powershell
python analysis/regime_prediction.py prepare   # 已有冻结协议时拒绝覆盖
python -u analysis/regime_prediction.py train
python -u analysis/verify_regime_prediction.py
python analysis/plot_regime_prediction.py
```

已完成实验只需运行核验和绘图，无需重训。完整配置、覆盖、逐窗口预测、模型、月份指标及日块区间在`outputs/regime_prediction_v1`。

原始数据位于 `../TBMData/TBMData`。脚本不修改原始文件，全部输出写入 `outputs`。
本项目使用当前已安装的Python环境，依赖版本见 `requirements.txt`。

从GitHub克隆后，先按[原始数据说明](../data/raw/README.md)运行`git lfs pull`和`python analysis/restore_raw_data.py`，以还原完整输入。

从项目根目录运行：

```powershell
$env:PYTHONIOENCODING='utf-8'
python -u analysis/audit_data.py
python -u analysis/check_overlap.py
python -u analysis/investigate_overlap.py
python -u analysis/build_baselines.py
python -u analysis/report_results.py
python -u analysis/verify_outputs.py
```

`audit_data.py`全量读取原始 `tbm_data*.csv` 的表头、时间和核心信号，并扫描未标机器编号的Excel文件。
其他传感器仅清点表头；缺失率、数值分布等质量统计聚焦F、T、n、v、p，不代表已验证全部辅助字段。
UTF-8和GB18030导出文件分别读取。`codes`、`common_using`、已分周期数据和zip备份不计作新增原始样本。
Excel单独审计，不因它有一百多万行就将它当成一台新机器。

`build_baselines.py`建立时间戳、缺口和数据集边界严格约束的多步预测：

- 输入仅为F、T、n、v当前和前3次观测及其差分、时间间隔；p不作为输入。
- 目标为未来F、T、v；30、60、120秒后首个真实观测作为标签，最大延迟5秒。
- 不插值、不提前使用未来转速，不跨越超过60秒的采样缺口，不跨字段口径不同的目录构造窗口。
- 预测起点要求四信号为正；历史和标签必须有限且非负。未来停机零值仍纳入评估。
- 按每台机器全部去重原始记录的60%/20%/20%时间戳划分训练/验证/测试；跨边界标签窗口清除。
- 同时间戳核心信号冲突的所有记录排除；相同记录仅保留一次。
- 对不同机器下时间戳和四个有效信号完全相同的记录，隔离涉及的原始文件双方，清单保存在`quarantined_files.csv`；不移动原文件。
- 每台机器训练最多6000窗口、验证和测试各最多10000窗口，种子42，均匀随机选取后恢复时间顺序。
- 基线为持久性、Ridge增量回归、HistGradientBoosting增量回归；回归模型输出裁剪到非负。
- 超参数预先固定，不使用验证/测试数据选择模型或调参。验证集指标单独保存，供后续研究使用。
- 同机器时间外推与留一机器两种协议使用同一测试窗口。留一机器完全不拟合目标机数据。
- 各时域仅纳入具有至少300训练、50验证、50测试窗口的机器；留一机器源域取这些合格机器的训练部分。
- 各目标原始尺度MAE/RMSE/R²按机器报告。跨机器总体结果取各机相对持久性MAE降低率的等权平均。
- 置信区间按预测起点所在的日分块重采样1000次；少于5日不报告区间。它不证明跨独立机器总体上的显著性。

`outputs/models`保存可重新加载的模型；`outputs/predictions`保存逐窗口真值、预测值、起止时间和实际时域。
`outputs/datasets`保留输入窗口及划分标签；`split_manifest.csv`给出每机分界时间。
单位未经设备字典确认，当前指标均以原始导出数值计量；不将推进压力替代推力，不构造功率、比能或地质标签。

再次运行审计会重建CSV缓存；已存在的Excel缓存会复用。如Excel原文件被替换，需要在确认后先清理对应生成缓存再重新审计。

## 最小验证方案

在设计新模型之前，先检验固定基线为何难以超过持久性：时间标签核查、A训练样本量、B简单基线与验证集选择、C按未来状态分层的事后误差归因、D公平的同机与留一机器比较、E毛刺污染（探索性）。
方案和预设判定规则见[最小验证方案与初步诊断](outputs/最小验证方案与初步诊断.md)，真实数据上的结果见[最小验证方案实验结果](outputs/最小验证方案实验结果.md)。

```powershell
python -u analysis/preliminary_from_aggregates.py   # 仅用已提交汇总，无需原始数据
python -u analysis/smoke_test_validation.py         # 合成数据自检，无需原始数据
python -u analysis/validation_experiments.py all    # 或 horizon、A、B、C、D、E 单独运行
python -u analysis/validation_experiments.py A --clean-train   # 训练池剔除毛刺的敏感性版本，D同理
python -u analysis/report_validation.py             # 按预设规则机械判定
```

实验读取基线生成的`outputs/datasets/`和`outputs/canonical/`；验证和测试窗口与基线完全相同，训练只用训练期窗口，模型选择只用验证窗口，未来状态只用于事后统计，不进入特征。
结果写入`outputs/validation/`；逐窗口预测、真值与未来状态写入`outputs/validation_predictions/`，不纳入Git。
不要同时运行两个实验进程：每个进程占4个线程，超额订阅会使拟合慢百倍以上。

## P0 可信机器与数据源清单

路线图第一步：解决跨机器数据重合、来源和单位问题。报告见[P0可信机器与数据源清单](outputs/P0可信机器与数据源清单.md)，输出在`outputs/p0/`。脚本只读原始CSV，依次运行：

```powershell
python -u analysis/p0_file_provenance.py   # 逐文件指纹：里程计数器、比值、采样、行哈希（行哈希缓存在outputs/p0_cache，不纳入Git）
python -u analysis/p0_counter_events.py    # 里程计数器跳变
python -u analysis/p0_trust_list.py        # 副本、外来行、单位检验，生成trusted_sources.csv和trusted_machines.csv
python -u analysis/p0_tbm9_regime.py       # TBM9转速列的证据
python -u analysis/p0_copy_columns.py      # 副本文件的逐列比较
python -u analysis/p0_near_duplicates.py   # 相同时间戳的近重复筛查（需要audit_data.py写出的outputs/canonical）
python -u analysis/smoke_test_p0.py        # 合成数据自检，无需原始数据
```

每个文件得到一个状态（`trusted`、`flagged`、`repair`、`signal_invalid`、`truncate`、`exclude`），判定规则和阈值写在`p0_trust_list.py`开头。
清单是文件级和行级的，不改动原始文件；基线和验证实验目前仍使用旧的“核心列相同的文件双方一起隔离”的处理，要到P5才按新清单重跑。

## 标准时序数据v1（P1）

路线图第二步：统一字段、时间戳和质量标记。数据卡见[标准时序数据v1数据卡](outputs/标准时序数据v1数据卡.md)。输入是P0的清单（`outputs/p0/`），输出在`outputs/standard_v1/`：每台机器一个parquet文件（不纳入Git，约80秒重建）以及字段字典、列映射、行账目、标记统计、采样与缺口、manifest和校验结果。

```powershell
python -u analysis/p1_standardize.py   # 读P0清单，写 outputs/standard_v1/（--machines TBM8,TBM9 可只建部分机器）
python -u analysis/p1_verify.py        # 81项检查：manifest、行账目、时间、标记、转速修复、原始数据抽查、与canonical缓存逐值对比
python -u analysis/smoke_test_p1.py    # 合成数据自检，无需原始数据
```

v1只改动三类东西：排除P0判定的副本和外来行、丢弃整行完全相同的重复行、按默认处理修复TBM9等机器的转速列（原值保留在`n_raw`）。其余读入的值与`canonical`缓存逐值一致。异常值只标记不删除，默认筛选是`valid_core`。

## 连续掘进段与阶段划分（P2）

路线图第三步：建立连续掘进段及阶段划分。报告见[P2分段与阶段划分报告](outputs/P2分段与阶段划分报告.md)。输入是v1（`outputs/standard_v1/`），输出在`outputs/segments_v1/`：段表、段表字典、汇总、参数敏感性、推进量对照、人工抽样验证包，以及每台机器一个逐行标签的parquet文件（不纳入Git，约10秒重建，逐字节一致）。

```powershell
python -u analysis/p2_segment.py       # 读v1，写 outputs/segments_v1/（--machines TBM8,TBM9 可只建部分机器）
python -u analysis/p2_checks.py        # 间隔限、停顿限和阶段参数的敏感性，推进速度积分与里程计数器对照
python -u analysis/p2_review.py        # 分层抽样98个段，写抽样表、figures.pdf和答题说明（--png 目录 同时写每段一张PNG）
python -u analysis/p2_verify.py        # 72项检查：表与标签互相一致、与v1逐行对应、独立重算分段和稳定阶段
python -u analysis/smoke_test_p2.py    # 合成数据自检，无需原始数据，含三种篡改必须被验证脚本发现
python -u analysis/p2_review_score.py --sheet outputs/segments_v1/review/<填好的文件>.csv
```

规则和参数在`p2_segment.py`开头的`PARAMS`并写入`manifest.json`。一个段是机器自己的掘进状态为开的连续行（TBM5在2023年前半段取推进工作状态等于3，两个状态都缺的行取信号），读数间隔不超过`max_gap_s`，且没有推力不大于0达`interrupt_s`的行；长段（≥`long_s`）按推力和推进速度达到本段稳定水平的90%和80%划分上升、稳定、下降。阶段码：0段外、1上升、2稳定、3下降、4段内但未命名阶段；运行状态：0掘进、1刀盘在转而不掘进、2刀盘不转、3转速缺失。标签与v1行序相同，`pd.concat([v1, labels[['seg_no','phase','op_state']]], axis=1)`即可使用。


## 规范分析数据集v1（P3）

路线图第四步：建立全运行与连续掘进两种数据视图。数据卡见[规范分析数据集v1数据卡](outputs/规范分析数据集v1数据卡.md)。输入是v1（`outputs/standard_v1/`）和P2的段表与逐行标签（`outputs/segments_v1/`），输出在`outputs/analysis_v1/`：每台机器一个parquet文件（不纳入Git，约10秒重建，逐字节一致）以及字典、清单、视图与窗口汇总、窗口账目、对已提交基线窗口的复现与对账、敏感性和验证结果。

```powershell
python -u analysis/p3_build.py         # 读v1和P2，写 outputs/analysis_v1/
python -u analysis/p3_regress.py       # 用同一套窗口函数重建已提交的27个基线数据集，并与分析数据集对账（需要outputs/canonical与outputs/datasets）
python -u analysis/p3_checks.py        # 读数间隔上限、目标规则、起点条件和视图定义的敏感性
python -u analysis/p3_verify.py        # 182项检查：与v1和P2逐行对应、独立重算视图、游程、窗口和汇总、逐字节重建
python -u analysis/smoke_test_p3.py    # 合成数据自检，无需原始数据，含十五种篡改必须被验证脚本发现
```

数据集是v1的全部行（行序不变）加列：P2的`seg_no`、`phase`、`op_state`，视图标志`view_boring`（P2段表中长段、找到稳定阶段、不停滞的段）、`view_strict`（再要求两端不被截断）、`view_steady`（其中阶段码2的行），游程编号`run_id`，以及每个步长的`win<h>_pos`（以该行为起点的窗口的目标行位置，-1为没有窗口）和`win<h>_level`（0没有，1全运行，2也在连续掘进视图，3也在稳定段视图）。窗口规则在`p3_windows.py`，与`build_baselines.py`的规则等价（4个读数的历史、30/60/120秒、间隔不超过60秒、起点活动、目标晚不超过5秒），`samples()`按已提交基线数据集的布局取出窗口；之后的基线应当从这里取窗口，不要再各写一份。
