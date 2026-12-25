# LongTutor 第二轮 420 人正向 KL 等权对照

从第一轮 SFT420 的同一份 LoRA 权重出发，复用 3.191 组存档中的训练包、样本顺序、公开输入、原标注示范、教师备课及冻结教师。仅把正向 KL 中前八个词元的权重从 3 改为 1，其余有效位置原本即为 1。按每条回复的权重和归约。CE 和 KL 系数均为 0.5。随机种子 42，批量 4，学习率 5e-5。正式更新 105 步。

## 入口与产物

在仓库根目录运行 `python -B -X utf8 -m scripts.experiments.equal420.prepare`，核对历史训练包后生成冻结计划和实际代码差异。已经准备好的归档供续用，每次失败或重试保留目录。所有产物存放在 `outputs/pa_opsd/equal420_20261221_r1/`。

Windows 从隐藏 Python 进程启动 `python -B -u -X utf8 -m scripts.experiments.equal420.remote smoke01 fit01`，环境变量 `PYTHONHASHSEED=0`、`PYTHONUTF8=1`。入口核对北邮端口、显卡 UUID、模型及起点。先排队四人真实短批，校验梯度、权重更新、教师保持冻结，以及四条部署首答的生成条件。短批通过后，正式组重新加载第一轮 SFT420，保存 420 条在线轨迹、105 步优化、权重和开发集 140 人的首答。生成贪心、批量 4、上限 192 词元。

评分沿用 LongTutor 固定上游提交的 Content 函数和同一版北邮 DeepSeek V4 Flash。复用两组经补齐的 140 人历史评分，首轮最多 160 请求。网关 502 及超时导致缺分后，使用 `python -B -X utf8 -m scripts.experiments.equal420.retry_score fit01` 只补评缺失牵涉的 22 条，累计上限 230 请求。实际 182 次，合并结果在 `scores_final/`。按当前题号聚类重采样 20,000 次。并列有效分母和缺分界限，保留空输出。诊断沿用同一外置预测，单独离线核对混淆矩阵，诊断裁判 API 调用为 0。

## 核验来源

- [实际运行包约定](../../../outputs/pa_opsd/equal420_20261221_r1/plan.json)
- [训练代码差异](../../../outputs/pa_opsd/equal420_20261221_r1/training.diff)
- [历史组原始逐人评分](../../../outputs/pa_opsd/privilege_missing_20261217_r1/final01/students.jsonl)
- [历史组汇总与原始路径](../../../outputs/pa_opsd/privilege_conflict_20261217_r1/final01/分组统计.md)
