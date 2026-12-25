# 第二路公开历史事件读出

[2026-12-19 首轮结果](../../../../outputs/pa_opsd/pedagogical_planning/event_readout_20261219_r1/结果.md)。本机 CPU 探针已实现。无模型服务、API、上游预测回写或封存评测。原 Harness 仅在评分时作为对照。第二版使用程序候选、公开筛选条件和学习的字段选择，不能作为纯神经网络成果。第一版没有训练语言生成或完整 KT 模型。

在 D:/OPSD 根目录使用 Python、torch CPU、NumPy、scipy、scikit-learn 和 joblib。以下 PowerShell 复跑必须用新目录。入口会拒绝已存在的阶段目录。各阶段控制台输出另存同名日志，出错停止。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$root = 'outputs/pa_opsd/pedagogical_planning/event_readout_' + (Get-Date -Format yyyyMMdd_HHmmss)
New-Item -ItemType Directory -Path $root | Out-Null
function Invoke-EventReadoutStage($stage,$module,[string[]]$params) {
    python -B -u -m "scripts.experiments.pedagogical_planning.event_readout.$module" "$root/$stage" @params *> "$root/$stage.log"
    if ($LASTEXITCODE -ne 0) { throw "$stage failed" }
}
Invoke-EventReadoutStage smoke02 run @('--short')
Invoke-EventReadoutStage fit01 run @()
Invoke-EventReadoutStage score01 score @("$root/fit01")
Invoke-EventReadoutStage refine_short01 refine @("$root/smoke02",'--short')
Invoke-EventReadoutStage refine01 refine @("$root/fit01")
Invoke-EventReadoutStage audit01 audit @($root)
Invoke-EventReadoutStage stress01 stress @($root)
Invoke-EventReadoutStage counts01 counts @($root)
Invoke-EventReadoutStage date01 date_check @()
Invoke-EventReadoutStage scope01 scope_check @($root)
python -B -m pytest -q -p no:cacheprovider tests/test_pedagogical_planning_event_readout.py
```

- run 读取 outputs/pa_opsd/gold_evidence_first/inputs_v1 下固定的 sft_memory_first、stage2、dev_prompts 和第一路 student_state_research/20261218_r1/handoff03/release 下题面及事件。核对源清单、顺序、严格前缀。训练只从前 420 人提取标签。smoke02 用前 64 人。输出配置、样本、弱监督位置、模型、首尾梯度、概率、逐题预测和摘要哈希。
- score 读取已冻结的预测、stage2 和 dev_references，按 sample_id 与 harness_release_20261216_r2、harness_memory_20261216_r4 配对。每组均按 140 人保留，四类顺序见 config.json。严格时序和完整前缀分别拟合。Memory 的空白归一精确匹配和非空数字串多重集只作离线核对。没有调用官方语义裁判。
- refine 使用第一版冻结的事件分数另训字段分类器与分层诊断。audit 合并结果。stress 对同题其他人逐一错配预测，并在真实事件上做合成问句干预。counts 核对首个数量和取数覆盖。date_check 留存单日计数的候选记录。scope_check 在固定分数下仅改变历史可选范围，保存全量回放、公开概念重建、两版回答和配对数字核对。date01 与 scope01 的 15 个数量由审阅者按参考逐行核实。所有阶段均为独立本机研究，未接入部署。
