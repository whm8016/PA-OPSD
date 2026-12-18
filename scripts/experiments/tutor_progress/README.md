# LongTutor 学生表现回放与导师时间表述

本机 CPU 入口。已跑完历史重建、三轮校正、独立验收、旧稿核对、三轮提词、重载复算与交互页。仅更新统计模型和外置替词表。7B 生成与 API 评分不在此入口。[本轮结果](../../../outputs/pa_opsd/tutor_progress_20261216_r1/结果.md) · [审阅](../../../outputs/pa_opsd/tutor_progress_20261216_r1/审阅.md)。

## 输入

在 D:/OPSD 运行。归档根目录为 outputs/pa_opsd。gold_evidence_first/inputs_v1 的 sft_legacy.jsonl 与 dev_prompts.jsonl 提供 420/140 份原始数据。tutor_claims_20261216_r1 的 original01、manual02、cross01、free01、archive01、pairs02 提供输入核验、原卡、旧回复、可关联的历史分数和九份训练输出路径与哈希。grounded_opd_bupt_20261215_r1/panel01/train.jsonl 提供实际训练输入。依赖同仓 tutor_repair 与 study_cards 的读入函数。只加载可信的本地 joblib。

## 复跑

已验证 Python 3.14.6、numpy 2.5.1、scikit-learn 1.10.0、joblib 1.6.0。下列 PowerShell 另建运行目录。每次重跑换根目录，保留阶段名，遇失败立即停止。首次归档另有失败的 fit01。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$root='outputs/pa_opsd/tutor_progress_'+(Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Path $root -ErrorAction Stop | Out-Null
function Invoke-TutorReplayStep([string]$entry,[string]$stage,[string[]]$inputs) {
    python -X utf8 -m "scripts.experiments.tutor_progress.$entry" @inputs "$root/$stage" *> "$root/$stage.log"
    if ($LASTEXITCODE -ne 0) { throw "检查 $root/$stage.log" }
}
Invoke-TutorReplayStep replay input01 @()
Invoke-TutorReplayStep estimate fit02 @("$root/input01")
Invoke-TutorReplayStep evaluate score01 @("$root/input01","$root/fit02")
Invoke-TutorReplayStep claims claims01 @()
Invoke-TutorReplayStep temporal scope01 @()
Invoke-TutorReplayStep audit audit01 @($root)
Invoke-TutorReplayStep skill skill01 @($root)
Invoke-TutorReplayStep validate verify01 @($root)
Invoke-TutorReplayStep view view01 @($root)
python -X utf8 -m pytest -q tests/test_tutor_progress.py
```

## 结果解释

replay 在严格过去生成 69 项特征与真实二分类标签，同秒统一揭晓。estimate 对四次树模型拟合保存权重，预测流仅暴露已完成月份的重训结果。evaluate 用三组各 40 人独立确认是否继承，五月按学生均权对数损失为主，另按概率排序取前半数错答量。score01/gates.json 和 summary.json 提供分母和区间。audit 从原始记录重建筛选并复算主要读数。

claims 为五组真实原文的事后分析。temporal 对另一批去重旧稿检查“刚才”后同句题号与时间。skill 按同人同题的草稿学词，在互斥当前题分组中验收。validate 重载权重，反转未来反馈复核时间界限，并逐字对照全部改稿。view01/时间词逐句核查.html 可离线打开。阈值用于检查明确的时间冲突，缺少时间证据的回复不推断正确，改稿不继承旧分。
