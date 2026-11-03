# 2026-11-03 当前研究交付包

当前保留模型：**TBM6→TBM5、100目标训练标签下的工况感知源预训练GRU**。共享GRU加四类轻量修正头，3165参数；五种子平均开发MAE398.42，相对普通迁移改善1.58%、相对持久性改善1.52%。源头重置／错配对照保留。五种子均按验证选回epoch0，收益来自联合源预训练，不归给目标梯度更新；另用1000个目标验证标签。

它属于“工况划分＋共享GRU＋工况条件修正头迁移”，对应方案A的条件预测头版本。当前研究取舍允许小幅局部收益；原预设主方向的失败、其他预算和方向的负结果保留。完整记录见[建模进展](../../analysis/outputs/建模进展与当前结论%20改.md)、[小幅收益保留决定](../../analysis/outputs/engineering_retention_20261103/小幅收益保留决定.md)及[TBM5/6实验](../../analysis/outputs/twin56_regime_v1/TBM5与TBM6工况迁移完整实验报告.md)。

## 包含内容

| 交付物 | 内容 | 保存方式 |
| --- | --- | --- |
| Git交付 | 最新及其依赖代码、历史正负结果、规程、指标、日志、图表、来源与哈希清单 | 当前分支提交并push |
| 保留模型描述 | 归一化、工况阈值、五个源检查点摘要、按验证选定默认种子和示例输入 | retained_model/bundle_config.json等随Git保存 |
| 模型权重与完整证据 | 五个保留权重及所有analysis缓存、模型、逐窗预测和原字节报告 | 本地_packages完整ZIP，不作为普通Git blob提交 |
| 原始输入 | 已有Git LFS无损原始归档及清单 | data/raw；不重复塞进本次ZIP |

原始数据、旧模型和旧指标不作覆盖。两份根目录下载论文PDF属于本地参考材料，未纳入研究提交或证据包。神经研究拟合累计25轮1041次；TBM8扩展只准备并核验数据，训练0次。打包和推理一致性检查不计新增研究拟合。

## 使用保留模型

完整ZIP展开后，retained_model/weights包含五个源权重。仅从Git克隆不会下载这些被忽略的派生权重，可从完整包恢复，或按下述流程重建。

```powershell
python -m pip install -r releases/2026-11-03/requirements-snapshot.txt
python analysis/predict_retained_regime.py --bundle releases/2026-11-03/retained_model --input releases/2026-11-03/retained_model/example_window.csv
```

输入恰好四条已按P0/P1统一的真实观测，列为time、machine、source_id、F、T、n、v；必须是TBM5、同一源文件、递增时间且间隔不超过60秒。工具自动归一化、计算工况、预测并反变换，输出原导出单位扭矩。它不修复任意原始导出字段。默认种子42由既有验证MAE选定，--seed可指定42—46；五种子平均指标不是默认单模型或隐含集成成绩。

[handoff_verification.json](handoff_verification.json)记录190个跨工况／时期的预测一致性检查与4类非法输入拒绝检查，均通过。推理入口不依赖训练数据、未来标签或训练脚本导入。

## 核验交付完整性

```powershell
python analysis/verify_work_release.py
python analysis/verify_work_release.py --archive _packages/tbm11-research-20261103.zip
```

git_artifacts.json记录Git规范化后的blob字节SHA-256及对象ID，默认检查当前HEAD。完整ZIP内部PACKAGE_MANIFEST.json记录原工作区字节，保留Windows历史CSV换行和封存哈希；ZIP旁verification.json记录整体SHA-256及逐文件回读结果。

两种哈希有不同用途：Git按.gitattributes规范化文本换行，旧实验的原字节哈希及绝对本机路径用于原工作区；不能把跨平台换行变化误判为指标被修改。跨路径重建应使用独立输出目录产生新本机哈希，不改写旧封存清单。

## 从原始输入复现最新套件

先按[data/raw说明](../../data/raw/README.md)取得已有LFS归档并运行`python analysis/restore_raw_data.py`。可信清单与审计metadata随Git交付；环境版本以本包快照为准。

```powershell
python analysis/reproduce_latest.py --run-root analysis/outputs/reproduction/20261103 --stage capacity
python analysis/reproduce_latest.py --run-root analysis/outputs/reproduction/20261103 --stage prepare
python analysis/reproduce_latest.py --run-root analysis/outputs/reproduction/20261103 --stage train
python analysis/reproduce_latest.py --run-root analysis/outputs/reproduction/20261103 --stage verify
python analysis/reproduce_latest.py --run-root analysis/outputs/reproduction/20261103 --stage plots
```

train阶段会执行已固定的390次神经拟合和28次统计拟合。它是完整复现，计算量明显大于单窗口推理；各阶段显式执行，不会因运行核验命令自动重训。也可用--capacity-dir复用已经重建的容量缓存。新输出与原封存目录隔离，原prepare入口拒绝覆盖已冻结协议的行为保持不变。

当前结果是回顾性开发证据，限定于设备、输入和预算；不作为双向稳定增益、独立工程验收、控制或预警性能结论。
