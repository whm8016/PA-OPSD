# 严格历史里的题型变化与诊断

2026-12-17，CPU 实验已完成。沿用固定训练 420 人、stage 140 人和开发 140 人。[方法约定](../../../../outputs/pa_opsd/tutor_distance_20261217_r1/预案.md) · [结果与审阅](../../../../outputs/pa_opsd/tutor_distance_20261217_r1/结果.md)

在 D:/OPSD 使用 .codex_tmp/diagnosis_probe_deps 下的 sklearn 1.9.1。设置 PYTHONPATH 指向该目录，PYTHONHASHSEED=0、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1、CUDA_VISIBLE_DEVICES=-1。用隐藏窗口依次运行 `python -X utf8 -u -m scripts.experiments.study_cards.tutor_distance.<模块> <参数>`。输出目录为 outputs/pa_opsd/tutor_distance_20261217_r1。以下是已存档的阶段名，复跑用新目录并同步更新 fit.py 和 predict.py 引用的本轮目录。禁止覆盖原输出。

| 模块与参数 | 输入、输出和检查 |
|---|---|
| prepare public01 | 复核 harness_public_20261216_r1 与固定划分。仅从公开消息提取题干、旧统计、新特征与历史位置 |
| fit smoke01 public01 smoke | 16 人，四类各 4 人，四种权重的真实短拟合 |
| fit fit01 public01 formal | 读取 harness_paired_20261216_r1 的五折与旧折外结果，420 人选权重，保存预先预测、模型与梯度 |
| predict replay01 fit01 | 重载模型，以公开前两条消息独立重算全部 280 人，不依赖预先缓存的特征 |
| score score01 replay01 | 核对旧模型的 280 条前缀预测，离线计算全部指标和按题重抽区间 |
| audit audit01 score01 | 互检十张混淆矩阵、同刻边界、无关特权字段不变性 |

新输入可调用 `predict.Predictor(Path("outputs/pa_opsd/tutor_distance_20261217_r1/fit01")).predict(public)`。输入含 sample_id、messages，返回三路标签和新特征使用的历史位置。该模型仅供复现实验，未接入生产 Harness。正式候选仍沿用原有 Harness。没有新语义请求。
