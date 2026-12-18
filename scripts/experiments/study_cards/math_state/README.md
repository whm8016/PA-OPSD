# LongTutor 学情与数学结构预实验

2026-12-18。代码为固定数据划分的研究验证。产物根目录为 [math_state_20261218_r1](../../../../outputs/pa_opsd/math_state_20261218_r1/结果.md)。原诊断、正文蒸馏和自进化入口保留。扩展抽取器和经验候选暂留本地审阅。

## 运行方法

在 D:/OPSD 仓库根目录，用 `python -B -X utf8 -m scripts.experiments.study_cards.math_state <阶段> <新的目录名> <参数>`。每次独立归档参数、代码快照、样本、日志、状态和散列。使用全新目录名，其他参数从 [运行索引](../../../../outputs/pa_opsd/math_state_20261218_r1/archive01/运行索引.md) 或各 `config.json` 的 `args` 复制。启动器固定离线模型设置、CPU 线程数和项目本机依赖目录 `.codex_tmp/diagnosis_probe_deps`。本轮 scikit-learn 版本通过 `fit_history01/settings.json` 记录。页面回归使用本机 Playwright Chromium。诊断与教学默认不访问评分 API。

| 验证点 | 入口与参考顺序 | 输入、输出及口径 |
|---|---|---|
| 题面抽取 | `common inventory01` → `freeze freeze01 inventory01` → `review review02 inventory01 freeze01` | 固定训练文件的公开消息；保存去重题面、抽样和冻结字段，人工表在评分时读取 |
| 历史正误 | `history history01 inventory01 freeze01 full` → `predict_history` 先单单元再全量 → `score_history`、`audit_history` | 时间、学生和题干隔离；落盘每条正误概率；按学生平均对数损失及 Brier |
| 近期增量 | `more_history`、`more_score` → `chronology`、`time_score`、`ranking` | 相同 125 个拟合与预测单元；整体/时窗/练习量、时序置换、同人和同题排序 |
| 四分类 | `endpoint prepare` → `endpoint fit` 单单元及全量 → `endpoint_score` → `boundary` | 加载固定训练、第二阶段及开发公开前缀。开发预测先保存，后核对官方标签。报告全部标签召回与矩阵 |
| 结构修正 | `second` 锁定/评分，`containment` 定位/敏感性，`stock_check`、`stock_score` | 留出题单人盲读，先锁定输出、后写判读，近期分析沿原冻结结构 |
| 教学第一问 | `panel panel02 freeze01` → 已归档 AutoDL 零更新生成 → `blind`、`reading`、`positions`、`supervision` | 同学生、同题、两种旧题顺序；盲读六项全通过；46 个原稿的固定前缀 KL 与 CPU 梯度核对 |
| 经验与复核 | `experience`、`candidate`、`viewer`、`view_check`、`archive` | 旧稿跨代回放、限定范围经验候选、原稿离线页面、归档核验 |

AutoDL 命令和模型、LoRA、回传散列另存于 [零更新回执](../../../../outputs/pa_opsd/math_state_20261218_r1/autodl01/回传核验.md)。需 GPU 时按项目约定通知，现有 184 稿可直接复用。失败的早期尝试保留在运行索引。主结果使用冻结结构，扩展规则的 100 题复核与 36 题守恒抽查也在索引里。
