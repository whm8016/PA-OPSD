# LongTutor 学情取证与诊断 Harness

## 写作模型实际用到了哪些证据

2026-12-16，[冻结写作模型的交叉实验](../../../../outputs/pa_opsd/harness_cross_20261216_r1/结果.md) · [实验包、参数、复算方法](../../../../outputs/pa_opsd/harness_cross_20261216_r1/README.md) · [逐人原文](../../../../outputs/pa_opsd/harness_cross_20261216_r1/逐人对照.html)。真实旧写作卡的找回基线为 56/69，另一个交替检索对照的 49/69 不能替代。新卡正文命中 38/69，原卡 48/69。新卡未改善 Content，保留原写作入口。E 是开发集上的探索性候选。

按下节的本地 Python 环境，在仓库根运行 `python -X utf8 -m scripts.experiments.study_cards.harness.writer_inputs PUBLIC.jsonl NEW.jsonl --arm E`。输入是 LongTutor 公开消息，只读 sample_id 和前两条消息。输出为 arm、id、prediction 和 public，后者直接交给冻结写作模型。A 旧卡旧诊断，B 新卡旧诊断，C 旧卡新诊断，D 新卡新诊断，R 逆序，E 共同答对题优先，后两者固定旧诊断。`--arm all` 输出六组。这个入口只构造提示，不生成或评分。

2026-12-16，本机 CPU 实测。实验独立于原有 PublicRouter 和 7B 训练，不覆盖旧权重。[研究结果](../../../../outputs/pa_opsd/harness_release_20261216_r2/结果.md) · [逐人核对](../../../../outputs/pa_opsd/harness_view_20261216_r2/逐人复核.html) · [方法和论文](../../../../docs/LongTutor_证据位置与教学检索_20261216.md)

## 对新输入运行

在仓库根目录执行。使用已归档的 sklearn 1.9.1 权重。输入为每行含 sample_id、messages 的原始公开 JSON，前两个消息包含官方历史、当前题与三个查询。部署忽略后续消息和特权字段。2026-12-16 的新入口是 [harness.py](harness.py)。旧入口和已有实验目录保持原状。

```powershell
$env:PYTHONPATH = '.codex_tmp/diagnosis_probe_deps'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$pkg = 'scripts.experiments.study_cards.harness'
python -X utf8 -m "$pkg.harness" PUBLIC.jsonl NEW.jsonl
python -X utf8 -m "$pkg.harness" PUBLIC.jsonl NEW_WITH_MEMORY.jsonl --fallback GENERATED.jsonl
```

- 输出 prediction、原分类 baseline、官方前缀和删同刻两个候选、原始历史中的 1 起始位置及可传给写作模型的 public 两条消息。保留原始正误，不推测学生当时用过的解法。旧题严格早于当前题，不含当前题号。分类器仍以官方前缀为主，不能当作只有严格历史的系统。
- 不提供回退时，memory_trace 返回可执行查询、答案和来源记录，unresolved_queries 标出待生成的查询。提供回退时，每行须有相同 _key、原顺序的 memory 三项。调用方须提供从同一份公开历史和查询生成的可信原始结果。复用必须核对内容，ID 不能单独证明历史一致。禁止将参考答案传作回退。规范化拒答与程序求值分开留痕。没有发起外部请求。
- 此处产生供训练或评测封装调用的中间结果。官方输出五字段、生成、重试和语义评分仍沿用 LongTutor 固定版上游，不能把本地代理分数当成官方得分。生成正文时请只取 public，不要把逐人复核或带参考的文件作为输入。

## 复查实验

[已完成的语义差值](../../../../outputs/pa_opsd/harness_memory_delta_20261216_r2/结果.md) 由独立归档的上游 Memory 子项判定产生。运行 `python -X utf8 outputs/pa_opsd/harness_memory_delta_20261216_r2/check.py` 即可用现有结果复算。preflight 模块只计量，scope 模块只比较有无当前题时的数字。二者和下方复查命令都不调用裁判。

以下模块的位置参数为新的、尚不存在的输出目录。各模块固定读取工作区中已核验的上游档案，因此可以单独重算，不会自动读最近一次复跑。跨目录变更请同步更新源码里的归档常量和摘要，保留旧档。复查时保留 Python 断言。Python 3.14、NumPy、SciPy、scikit-learn、joblib、threadpoolctl 和原项目依赖。复现语义消融另需 PyTorch CPU、transformers 与 [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 在 data/pa_opsd/bge-small-zh-v1.5/ 同提交目录，source.json 是该提交含 blobs 的元数据。部署不加载 BGE。

```powershell
$run = 'outputs/pa_opsd/harness_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
foreach ($part in @('features','experiment','selective','encode','semantic','paired_fit','memory','swap','verify','audit','release','replicate','stress','viewer')) {
    python -X utf8 -m "$pkg.$part" "$run/$part"
    if ($LASTEXITCODE -ne 0) { throw $part }
}
python -X utf8 -m pytest -q tests/test_evidence_harness.py tests/test_study_card_base.py tests/test_study_card_pairs.py tests/test_training_free_memory.py
```

| 模块 | 数据、对照和产物 |
|---|---|
| features | 从 gold_evidence_first/inputs_v1 构建 420 + 140 + 140 的公开候选与强基线，保存 public.jsonl。训练行中旧分类器的整池输出禁止拿来训练或计折外分。 |
| experiment、learn | 仅训练 420，两个条件选择模型和分类器候选。ranker.json、分组、权重、盲预测与配对结果。 |
| selective、encode、semantic | 多视图纠错与冻结题面嵌入消融。选中结果未超过旧分类器。 |
| paired_fit | 420 和 560 分开训练，输出权重、折外预测、选择与独立开发结果。420 的 base0 为部署候选。 |
| memory | 与原 memory_budget_paper/gpu_run1 的缓存逐人配对，保留原答、查询和来源位置。 |
| swap、stress | 反转同正误相关记录，额外核对完全同知识点集合的换序。保存位置映射后的检索结果。 |
| verify、audit、release | 先复算原始三条候选，再核验过滤和诊断时间复核，输出 public.jsonl、paired.jsonl、perturb.jsonl 及 summary.json。 |
| replicate | 560 人连通组 5 折，三个种子分别保存模型参数和折外预测。 |
| viewer | 从已落盘结果生成本地 HTML，包含参考，只能用于分析。 |

训练引用按唯一历史题号核对，解析方括号、短范围和列表。多条引用任一命中计 1。重复题号不作为可定位监督。四分类保留全部分母。固定比较按当前题号聚类做 10,000 次配对重采样，种子 42。比较开发集时注意该面板历经多轮探索。
