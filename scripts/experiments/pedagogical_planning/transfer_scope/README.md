# 第二路　数学关系监督、迁移不足与记忆范围

[实验报告](../../../../outputs/pa_opsd/pedagogical_planning/transfer_scope_20261219_r1/结果.md) · [迁移不足逐人重放](../../../../outputs/pa_opsd/pedagogical_planning/transfer_scope_20261219_r1/detail01/逐人复盘.md)

本机 Python、NumPy、SciPy、torch CPU、scikit-learn、joblib。只在当前工作区根运行。历史输入来自 gold_evidence_first/inputs_v1，标签只用于 420 人训练和预测落盘后的对应评测。复用第一路静态索引、12 月 19 日 transfer420 的 build03、structure420、已有 BGE 题面向量与上一轮 event_readout 权重。训练标签在 data01/supervision.jsonl 和 pairs.jsonl。new 表的题面解法、参考原因、题号和人物 ID 均不直接作为分类特征。第一路 teacher_clean 只核对卡片顺序。所有对照是开发探索。

## CPU 复跑

以下命令在独立目录重建数据和模型。已运行的另一次对照 d01 未含相同阈值无表组，d02 同时包含原预测与此新增对照。explain 将 d01、d02 对应的原列逐人核对。新目录直接复跑两次得到相同列。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:PYTHONUTF8='1'
$out='outputs/pa_opsd/pedagogical_planning/transfer_scope_'+(Get-Date -Format yyyyMMdd_HHmmss)
New-Item -ItemType Directory -Path $out | Out-Null
function Invoke-TransferScopeStage($entry,$name,[string[]]$params) {
    python -B -u -m "scripts.experiments.pedagogical_planning.transfer_scope.$entry" "$out/$name" @params *> "$out/$name.log"
    if ($LASTEXITCODE -ne 0) { throw "$name failed" }
}
Invoke-TransferScopeStage replay replay03 @()
Invoke-TransferScopeStage prepare data01 @()
Invoke-TransferScopeStage diagnose dshort01 @("$out/data01","short")
Invoke-TransferScopeStage diagnose d01 @("$out/data01")
Invoke-TransferScopeStage diagnose d02 @("$out/data01")
Invoke-TransferScopeStage assess eval01 @("$out/d01")
Invoke-TransferScopeStage assess eval02 @("$out/d02")
Invoke-TransferScopeStage isolate isolate01 @($out)
Invoke-TransferScopeStage explain detail01 @($out)
Invoke-TransferScopeStage matched matched01 @($out)
Invoke-TransferScopeStage matched_eval matched_eval01 @($out)
Invoke-TransferScopeStage remember mshort01 @("$out/data01","short")
Invoke-TransferScopeStage remember m01 @("$out/data01")
Invoke-TransferScopeStage memory_eval meval01 @("$out/m01")
Invoke-TransferScopeStage gate_audit gate01 @($out)
Invoke-TransferScopeStage inference infer01 @($out)
Invoke-TransferScopeStage handoff handoff02 @($out)
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_pedagogical_planning_transfer_scope.py tests/test_pedagogical_planning_event_readout.py
~~~

[Memory 语义配对和扰动](../../../../outputs/pa_opsd/pedagogical_planning/transfer_scope_20261219_r1/Memory.md)。gate_audit 只测冻结模型对删除指定唯一记录、同题换历史的敏感性。以下离线回放需原账本、原版函数及 OpenAI Python 包，不发网络请求。运行于上述新建的输出目录。

~~~powershell
Invoke-TransferScopeStage paired_memory grade01 @('outputs/pa_opsd/pedagogical_planning/transfer_scope_20261219_r1/judge01')
~~~

- replay 将三个种子的旧模型分别与原前缀、排除同刻的前缀交叉，严格复现自己的归一化及原概率。prepare 对齐 700 人，只有题面和行为输入进入 public 文件。第一路审核的题对本身也能出现在不同学生的历史里，同一旧题成绩由本人事件决定。
- diagnose 的树模型只看训练侧题对审核标记。按当前题簇分五折，拟合外折诊断时，内层关系模型同时剔除外折及目标训练行所在折。部署关系分来自五个折模型的均值。四分类和 P/T 二分类均用类别平衡的逻辑回归，特征标准化和题面词表在训练行拟合。阈值只按训练折外 Macro-F1 和预测迁移总数与 43 的微小偏差惩罚选择。两种时间口径都是 −0.4。参考门槛沿用项目已有的遗忘和概念缺口判定逻辑。isolate 与 matched 复用该阈值，只改变题对监督。模型在 d02，折外与外部预测分置，评测入口 assess 读取外部参考。
- inference.infer 接收研究根目录、公开用户消息正文列表和旧 Harness 的三份记忆回答列表。只依赖冻结模型、训练配置和已缓存的公开题面 BGE 向量。新题面未收录时拒绝静默填充，不是面向任意题库的服务。Diagnosis 无需旧预测。Memory 对已有回答选择保留、重新计数或拒答。推断不传 Q 序号。训练拒答目标按文字参考中 Unknown 或未知开头取值，无法穷尽复合问句。
- meval01 仅为离线排查。judge 和 campus 为本轮特定开发集的一次性账本，旧授权不能复用。paired_memory 只从原始账本回放，不读取密钥，不发请求。原版函数固定 LongTutor ba40af3，输入是单问答，比较分母 420，未改变的答案差值为 0，绝对分数未知。禁止将历史评分差值直接加到本轮。
- handoff02 仅供第三路训练研究，严禁直接加载到部署端。折外错误样本由未校准的严格分支产生，供挑战集排查。folds.jsonl 限定经验源和验证组，排除验证当前题簇出现在源首选旧题的重叠。实际跨代训练还须在外折内重建经验，否则别折 OOF 的模型可能见过本折标签。正式 OPSD 仍从固定教师 v3.py 或 cycles.py 进入。本轮无新 7B 训练。
