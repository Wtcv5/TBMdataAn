# TBMdataAn

TBM运行数据审计与初始预测基线。项目检查多设备导出数据的字段完整性、时间连续性和跨设备重复，并建立严格按时间划分的多步预测比较。

## 本轮结果

- 审计1,531个原始CSV，共7,628,284行，另审计Excel汇总表1,035,283行。
- 发现不同TBM编号下的时间戳和四个核心信号存在完全相同记录；在当前基线中隔离相关源文件双方，共210个文件。
- 清理后，TBM5、TBM6、TBM8、TBM9、TBM10满足本轮训练、验证和测试条件。
- 比较持久性、Ridge增量回归和梯度提升树，预测30、60、120秒后的推力、扭矩和推进速度。
- 当前回归模型尚未稳定超过持久性基线；设备单位及部分数据来源仍待核实。

## 查看结果

- [完整审计与预测基线报告](analysis/outputs/审计与预测基线报告.md)
- [逐设备指标](analysis/outputs/baseline_metrics.csv)
- [设备等权汇总指标](analysis/outputs/baseline_macro.csv)
- [隔离文件清单](analysis/outputs/quarantined_files.csv)
- [核验结果](analysis/outputs/verification.json)
- [复现步骤和评估协议](analysis/README.md)

## 复现

使用Python 3.11，依赖版本见[requirements.txt](analysis/requirements.txt)。先按[原始数据说明](data/raw/README.md)下载Git LFS压缩包并运行`python analysis/restore_raw_data.py`，将原始数据还原至`TBMData/TBMData/`；再按[分析说明](analysis/README.md)依次运行审计、重复核查、基线、报告和验证脚本。

仓库包含代码、审计统计、模型指标、报告、图表，以及通过Git LFS保存的全部原始输入无损压缩包和SHA-256清单。解压后的原始目录、重复压缩备份、本地Python环境及生成的Parquet数据集、模型二进制、逐窗口预测缓存不纳入Git；这些派生文件可通过脚本重建。

原始数据的设备编号与真实来源需进一步核对。当前指标使用未经单位转换的导出数值，不应据此推断地质状态、故障风险或最优控制策略。

## KRTD-Net v3 实验与 AEI 论文资产

- `krtd_exp/`：KRTD-Net v3 核心模型（`models/krtd_net_v3.py`）、AEI 基线（`models/aei_baselines.py`）、形式化热过程知识图谱编译器（`kg/thermal_kg.py`）及实验入口脚本（`run_krtd_v3.py`、`run_aei_baselines.py`、`run_engineering_eval.py`）。
- `krtd_exp/results/v3/`：v3 实验汇总表、逐段 RMSE、JSON-LD 知识图谱实例（`tbm10_thermal_kg.jsonld`）、反事实与工程评估结果及轻量级模型权重（大体积预测缓存 `predictions/*.npz` 通过 `.gitignore` 排除，可由脚本复现）。
- `paper/manuscripts/`：AEI 论文定稿（`KRTD_Net_AEI_Manuscript_v15_EN.docx`）。
- `paper/figures_v15/`：v15 全套矢量图表（Fig. 1–14，含一体化共享 X 轴版 Fig. 8 及脚本 `generate_v15_fig3_fig8.py`）。
- `paper/scripts/`：统一期刊绘图样式（`plot_style.py`）与各章节图表/文稿生成脚本。
