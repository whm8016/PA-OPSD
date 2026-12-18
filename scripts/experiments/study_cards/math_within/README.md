# 固定引证复核数学步骤

2026-12-17。已完成，复用 14 组 Qwen2.5-7B-Instruct 的原卡正文和北邮旧评分，无新增裁判请求。[结果和审阅](../../../../outputs/pa_opsd/math_within_20261217_r1/结果.md) · [复核约定](../../../../outputs/pa_opsd/math_within_20261217_r1/预案.md) · [过程模型约定](../../../../outputs/pa_opsd/math_within_20261217_r1/读出约定.md)

从 D:/OPSD 运行 `python -X utf8 -u -m scripts.experiments.study_cards.math_within.<模块> <参数>`。输出在 outputs/pa_opsd/math_within_20261217_r1。以下列出已归档的阶段名。复跑时换新的 BASE，exact.py 的独立入口也换根，保留既有归档。各阶段重定向标准输出和错误到独立日志。模型读出用无窗口进程且 CUDA_VISIBLE_DEVICES=-1、HF_HUB_OFFLINE=1、OPENBLAS_NUM_THREADS=1、ONEDNN_PRIMITIVE_CACHE_CAPACITY=16、DNNL_PRIMITIVE_CACHE_CAPACITY=16、TOKENIZERS_PARALLELISM=false。复用 step_guard 的 Skywork-o1-Open-PRM-Qwen-2.5-1.5B 本机缓存和冻结哈希。无需凭据。

| 模块和参数 | 工作内容 |
|---|---|
| pack pack01 | 核验 citation_value 已有原稿、同组提示和引用。排除 evidence_gate 复核过的 20 道纯文字题。输出 43 题流向和 111 稿匿名文件 |
| labels labels01 | 只对固定匿名清单写入逐稿复核与理由，换清单必须重新审阅 |
| score score01 | 从 time_binding 的 archive 核对评分身份，对每题的 P 和 E 两类分别求均值。检查完整缺失边界、去一题、去一个模型、长度限制 |
| exact exact01 | 重新加载 14 组原文和学情卡，核对题号、时间及正误。按所有缺失均分枚举符号检验和符号翻转 |
| overlap overlap01 | 复查 math_content 和 plan_bridge 中既有匿名正文，剔除同文以及关联整题 |
| reader cpu01 pack | 独立准备 111 稿，附 1 份历史复现锚点。只写公开题面与原文 |
| reader cpu01 math math01 | CPU 先跑 7 稿，核对原读出，随后整批重跑，保存每行分数、词元和位置 |
| rank rank01 | 核验冻结与词元位置。比较末行、最低行、各行均值，给出排名和选稿得分差 |
| replicate replicate01 | 按原 20 题同文摘要和逐行内容复算三种排序 |
| view view01 | 写入离线页面。通过 `node tests/check_math_within.js outputs/pa_opsd/math_within_20261217_r1/view01/固定引用看数学步骤.html` 逐页检查 |

旧预案、原样本、页面及结果只读。当前复核的统计量为研究排查项。评分范围、每个对照的分母和不可归因项见结果文档。
