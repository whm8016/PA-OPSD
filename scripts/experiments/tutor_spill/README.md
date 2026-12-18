# 7B 局部修正训练怎样改变旧题编号

2026-12-16。研究对象为同一份联合 42 加每轮重选负例的局部增量。运行在[单独目录](../../../outputs/pa_opsd/tutor_spill_20261216_r1/)，保留[约定](../../../outputs/pa_opsd/tutor_spill_20261216_r1/预案.md)、[审阅](../../../outputs/pa_opsd/tutor_spill_20261216_r1/审阅.md)和[读数](../../../outputs/pa_opsd/tutor_spill_20261216_r1/结果.md)。仅供开发研究，未接入默认系统。代码按本次已归档依赖编写。

## 输入与复现

工作目录为仓库根目录。源是 [tutor_replay](../tutor_replay/README.md) 的 input01、formal、公开 dev 清单、联合 42 部署回复，以及 [tutor_drift](../tutor_drift/README.md) 第二次运行 full 的父代轨迹。原始输入、词表、权重和回执摘要见 train.py、paths.py。需要 Qwen 对应 tokenizer、PyTorch、NumPy、safetensors 和项目的 Python 依赖。下列是本轮模块参数记录。目录已存在时拒绝覆盖。复跑到新实验目录时将 train.BASE 和 panel.ROOT 指向新的根，复制各项约定，保持各阶段子目录名或同步改动依赖。路径中的 01 和 02 都有含义。Windows 日志请用隐藏进程重定向输出和错误。

```text
python -m unittest discover -s tests -p test_tutor_spill.py
python -m scripts.experiments.tutor_spill.train short short01
python -m scripts.experiments.tutor_spill.train full full01
python -m scripts.experiments.tutor_spill.measure full01 measure02
python -m scripts.experiments.tutor_spill.move short moveshort01
python -m scripts.experiments.tutor_spill.move full move01
python -m scripts.experiments.tutor_spill.cross short crossshort01
python -m scripts.experiments.tutor_spill.cross full cross01
python -m scripts.experiments.tutor_spill.report report02
python -m scripts.experiments.tutor_spill.calibrate short calshort01
python -m scripts.experiments.tutor_spill.calibrate full cal01
python -m scripts.experiments.tutor_spill.calibrate assess loc01
python -m scripts.experiments.tutor_spill.trace_test trace01
python -m scripts.experiments.tutor_spill.paths paths01
python -m scripts.experiments.tutor_spill.credit short creditshort01
python -m scripts.experiments.tutor_spill.credit full credit01
python -m scripts.experiments.tutor_spill.column short columnshort01
python -m scripts.experiments.tutor_spill.column full column01
python -m scripts.experiments.tutor_spill.figure fig01
```

- train、move、cross 只在本机已核验的 7B 隐状态上重训输出层的增量。对照、阻断、同稿或跨题换位均保留逐步权重摘要、输出梯度变化、采样索引和最终权重。measure、report 计算每位学生每个数字在首个编辑词元的相对分数与配对区间。每个数字独立训练，不能将十个结果相加当作一次联合训练。
- calibrate 在固定原增量上拟合一个常数向量。loc01 用 38 份已知错稿比较段平均对数概率。trace_test、paths 和 credit 读相同的原始部署轨迹，分别做数值复现、固定前文的局部替换、已实现动量分解。column 每步恢复非目标参数，单列保留更新，检验编号处的局部变化。各自的 done.json 或入口日志留有核验。figure 输出 PDF 和 PNG。
- 正式部署仅用原存档种子 1216。GPU 环境和程序清单在运行目录的 train.tgz、plus.json、runplus.sh、deploy.py 和 verify.py。前向命令为 `bash runplus.sh smoke`，核验 4 人后 `bash runplus.sh full`。使用北邮接入指南和经过无窗口实测的 hidden.py、runextra2.py 执行启动、监控和回传。实例、路径和权重均按当时作业绑定，不能对新实例直接重放旧 PID 或端口。每阶段每次使用独立运行路径。smoke 和 full 都冻结模型。
- 回传校验生成 check_smoke、check_full，包含离线诊断、原文、匿名清单和配对。运行 `python -m scripts.experiments.tutor_spill.panel panelsmoke01 smoke` 以及 `python -m scripts.experiments.tutor_spill.panel panel02 full`。核对匿名无图题后 `python -m scripts.experiments.tutor_spill.panel math03 panel02 labels01/review.txt`。标签文件按行写随机编号、E/P/U 可带 D、证据。脚本检查完整覆盖，指标见[部署核对](../../../outputs/pa_opsd/tutor_spill_20261216_r1/部署核对.md)。
- 这些入口不访问裁判。单列和等量换位均为附加分析。未按错误位置提示部署模型，未将局部得分、编号命中或人工判读折算成官方教学分。
## 复核与原文

```text
python -m scripts.experiments.tutor_spill.first first01
python -m scripts.experiments.tutor_spill.view view01 full
python -m scripts.experiments.tutor_spill.view_check view01 preview03
python -m scripts.experiments.tutor_spill.confirm confirm02
```

first 在 column01 之后查 7 列首次分歧和卡内可行前缀。view 另读取同实例 tutor_digit_20261216_r2 已核验的真实干预结果，view_check 用 Playwright 本地离线核对六组展示。confirm 是本轮归档专项核对，需要原始 panel01、source01、math02 及修正后的 panel02、math03 两套档案。首次合并旧引用标志与数学判定重名，保留了源文件快照和失败栈。正式使用 grade.py 拆开字段并从 panel.py 直接调用。匿名清单、逐题标签和统计复算前后逐项一致。

追加敏感性分析运行 `python -m scripts.experiments.tutor_spill.sensitivity sensitivity01`。在 confirm02 通过后按当前题等权、逐题剔除，沿用原 86 人标签，区间按题重抽一万次，仅作补充。
