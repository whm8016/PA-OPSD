# 用训练示范预测讲解方向

2026 年 12 月 16 日。[结果与局限](../../../../outputs/pa_opsd/tutor_vector_20261216_r1/结果.md) · [预案](../../../../outputs/pa_opsd/tutor_vector_20261216_r1/预案.md)。实现为 CPU 研究回放，未替代主线写作模型。

输入为 lesson_rank_20261216_r1/pack01 已核验的训练示范、在线草稿和开发原稿。BGE 本地快照见 harness/encode.py。运行时将 PYTHONPATH 设为仓库根和 .codex_tmp/diagnosis_probe_deps，CUDA_VISIBLE_DEVICES 为空，HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE 为 1，PYTHONHASHSEED 为 0，OMP、MKL 和 OPENBLAS 各 1 线程。BGE 编码器用 4 线程。以下为从仓库根运行的子进程参数，Windows 隐藏启动，标准输出和错误分别记录，上一阶段成功后再做下一阶段。

```powershell
$m = 'scripts.experiments.study_cards.tutor_vector'
$d = 'outputs/pa_opsd/tutor_vector_replay_NEW'
New-Item -ItemType Directory $d
Copy-Item outputs/pa_opsd/tutor_vector_20261216_r1/预案.md $d
python -X utf8 -m "$m.encode" "$d/probe01" --probe
python -X utf8 -m "$m.encode" "$d/encode01"
python -X utf8 -m "$m.fit" "$d/encode01" "$d/fit01"
python -X utf8 -m "$m.freeze" "$d/encode01" "$d/fit01" "$d/freeze01"
python -X utf8 -m "$m.evaluate" "$d/freeze01" "$d/eval01"
python -X utf8 -m "$m.sensitivity" $d "$d/audit01"
python -X utf8 -m pytest -q tests/test_tutor_vector.py
```

encode 写出文本、长度、归一化向量与源哈希。fit 仅用最前 420 人训练和选择系数，保存五折、模型、优化证据。freeze.rank 在移除示范后的 420 份公开支持样本和至少一个新学生上计算六候选分数，不用开发集批内统计。部署需要支持样本的特征、训练权重、预测策略和同题六稿。evaluate 绑定归档评分与缺分，再算聚类区间。sensitivity 是事后稳定性分析，不改变冻结结果。
