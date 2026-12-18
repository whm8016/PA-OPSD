# LongTutor 第一路　题目数学结构与学生状态

本目录研究两个问题。看到一道题时，哪些个人历史能帮助估计学生的答错概率？对于同一个人，这些信息能否帮助定位更容易错的题？两者分开评估。另跟踪一次已知错误之后，该学生首次遇到同类新题时的真实表现。

## 快速验证

在仓库根目录运行。第一条使用 Python 标准库和合成事件，后两条分别用独立重采样和穷举核对计分。三条都不需学生数据、模型权重、GPU 或网络。使用 Python 3.11 以上并保留断言。统计核验需安装 numpy、orjson、scipy、numba 和 scikit-learn。

~~~bash
python -I -B -X utf8 tests/student_state_research/test_public.py -v
python -B -X utf8 scripts/experiments/student_state_research/run.py verify_score public_score01
python -B -X utf8 scripts/experiments/student_state_research/run.py components public_parts01
~~~

后两条将配置、代码快照、核验结果和日志写入 `outputs/pa_opsd/student_state_research/20261218_r1/<新目录名>/`。重复运行时请用未占用的目录名。通用入口为 `run.py <模块名> <新目录名> [模块参数...]`。每个模块的 `run` 函数列出依赖名，已有档由 `source` 按名读取。已有上游的历史默认值不会随新输出自动改变。

## 审阅顺序

| 关心的问题 | 代码 | 检查点 |
|---|---|---|
| 人、题、截止时刻是否一致 | [lock](lock.py)、[panel](panel.py)、[precise](precise.py) | 训练 420 人按人五折，二阶段和开发各 140 人。按月训练，标签在月初前已揭晓。本人特征只读严格过去，同伴统计限训练人员并排除本人。 |
| 具体数学要求是否一致 | [catalogue](catalogue.py)、[algebra](algebra.py)、[structure_edges](structure_edges.py) | 保留多条路径。分开比较操作、条件、所求角色、跨情境及题簇，未知与不需要分开。 |
| 局部成绩能否超过练习机会 | [fit](fit.py)、[structfit](structfit.py)、[precise_donors](precise_donors.py) | 先加入练习机会再加表现，比较同能力他人替换与本人历史批内保总分轮换，核对替换覆盖。 |
| 序列模型能否复核 | [net](net.py)、[deepfit](deepfit.py)、[sequence_replay](sequence_replay.py) | 整批排除同时刻反馈，按时间截断重放。批次版 AKT 是研究实现。语义向量从题干取得，序列分支沿用早期数学编码。 |
| 再错和下一题是不是同一任务 | [next_lock](next_lock.py)、[relink](relink.py)、[math_link](math_link.py) | 区分下一次唯一可识别的单题、锁定后题和重配后题。没有遇到后题保留缺失，重配单列分母。 |
| 风险与定位如何拆开 | [estimates](estimates.py)、[components](components.py)、[offsets](offsets.py)、[pairscore](pairscore.py) | 按人等权损失与人内 AUC，按学生和题簇重采样。再把损失分成错题数和给定错题数的位置两部分，区分同批和跨批题对。分解仅用于事后计分。 |
| 如何向导师提供事实 | [lookup](lookup.py)、[audit_package](audit_package.py)、[合成测试](../../../tests/student_state_research/test_public.py) | 程序负责按样本、题号、时点和版本取证。整题正误只给一次监督，既不构造步骤掌握真值，也不生成个人错因。 |

详见[第一轮对照](../../../docs/student_state_research/第一轮对照.md)、[批次计分分解](../../../docs/student_state_research/批次计分分解.md)与[人内排序拆解](../../../docs/student_state_research/人内排序拆解.md)。这些是不同阶段的研究约定。后续探索应与最初设定分开解读。

## 完整回放的依赖与边界

公开仓库提供代码、方法说明与合成校验。真实样本、逐题标注、模型、测试用交付包和运行档未随代码发布。仅凭公开仓库不能重建原有研究数字。具体依赖如下。

- 旧归档位于 `outputs/pa_opsd/step_state_20261218_r1`、`outputs/pa_opsd/error_followup_20261218_r1`。详细清单与检查见 [lock.py](lock.py)。语义分支另需 XES3G5M 的 `qid2content_emb.json`。人工核对和结构解析需在本目录提供受控的 `blind_review.tsv` 和 `reading_*.tsv`。
- 复核已有预测时主对照用 `score <新名> ms_train01 ms_ext01`，新结构用 `structscore <新名> structure_fit02`，重配用 `math_score <新名> repeat_fit02`，序列用 `seqscore <新名> 03_02_02`。这些命令依赖相应的历史档和匹配的上游校验。历史汇总核对需原始版本文件与哈希。
- 序列训练另需 CPU 版 PyTorch，符号检查需 SymPy。离线页面检查使用 Playwright，可用 `LONGTUTOR_CHROME` 指定本机浏览器。图像校样脚本由 `LONGTUTOR_PROOF_SVG` 指定，属于可选外部工具。
- 受控环境内可执行 `python -I -B -X utf8 tests/student_state_research/test_release.py <handoff03/release路径>`。生产查询用 `Store.get_state`、`Store.replay` 和 `Store.facts`，对接方负责保留完整历史和日志。低层 `build_state` 不能单独验证历史末尾是否缺失。当前范围不涉及导师训练、正文评分或学习效果验证。
