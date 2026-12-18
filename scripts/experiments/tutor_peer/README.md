# 同题多学生的教学偏好对照

本地离线实验。已完成 CPU 短批、三轮偏好重拟合、冻结找错和保留原选择对照、负对照、跨生成模型回放及复算。无 7B 参数更新。新代码同一工作区使用 scripts.experiments.study_cards 下的现有实现。[结果](../../../outputs/pa_opsd/tutor_peer_20261216_r1/结果.md) · [原理](../../../outputs/pa_opsd/tutor_peer_20261216_r1/原理与论文.md) · [交互页](../../../outputs/pa_opsd/tutor_peer_20261216_r1/view01/逐题核对.html) · [审阅](../../../outputs/pa_opsd/tutor_peer_20261216_r1/审阅.md)。

## 运行

在 D:/OPSD 使用已配好的本机 Python、.codex_tmp/diagnosis_probe_deps 和本地冻结 BGE。只读现有可信的原始归档。rerun.ps1 设置离线和线程环境，依次运行 policy、run、contrast、evaluate、reference、placebo、diagnose、transfer、repeat、transport_eval、verify。已有目录会中止，每次换新路径。生成查看页为单独步骤。

```powershell
$d='outputs/pa_opsd/tutor_peer_'+(Get-Date -Format 'yyyyMMdd_HHmmss')
& ./scripts/experiments/tutor_peer/rerun.ps1 -Directory $d
if ($?) {
    python -X utf8 -m scripts.experiments.tutor_peer.viewer "$d/view01"
}
python -X utf8 -m pytest -q tests/test_tutor_peer.py tests/test_tutor_progress.py tests/test_tutor_repair.py tests/test_tutor_claims.py
```

## 输入和中间结果

- 主输入为 outputs/pa_opsd/lesson_rank_20261216_r1/pack01、tutor_vector_20261216_r1/encode01 及 freeze01。训练六路在线草稿、开发六路原序文字和冻结分词及模型散列由原 pack 的固定路径核验。另依赖 math_content_20261216_r1 旧标注和 tutor_claims_20261216_r1/archive01 旧回执。首次运行的五份本地研究约定从 tutor_peer_20261216_r1 复制。transfer.py 的 POOLS 列出两组迁移来源。reference.py 在锁定后只为分析读取开发示范，不能提前调用以生成监督。
- 每次输出有 status.log、各入口日志、smoke02、train02、match01、score01、ref01、null02、audit01、pool01、repeat01、external01、verify01。train02/cycles.json 包含六组索引、每次实际比较与验收。external01/results.json 汇总主池与两个迁移池。学生列表和解码文本保存在 external01 下的三份 jsonl。viewer 读取复算凭据后才出页面。
- 140 名开发学生固定，未启封。单一学生内逐稿四维平均，跨学生等权，重复种子在每人内平均。先把同稿相消，再对剩余缺分取 1 到 5 的全分母界，按当前题聚类。主种子两主比较报告 97.5% 外侧区间，探索性报告 95%。不执行裁判请求。
- 首次源码原样留在输出 source_snapshot，现行版完成全量复跑。对照历史锁时须使用对应版本源码。可在 [复跑状态](../../../outputs/pa_opsd/tutor_peer_20261216_r2/status.log) 和 [逐文件比较](../../../outputs/pa_opsd/tutor_peer_20261216_r2/compare.json) 查验。
