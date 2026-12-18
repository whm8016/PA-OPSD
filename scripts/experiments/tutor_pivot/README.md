# 引用学情后改变教师的一个生成词元

[初步实验目录](../../../outputs/pa_opsd/tutor_pivot_20261217_r1/) · [准入方案](../../../outputs/pa_opsd/tutor_pivot_20261217_r1/准入.md) · [2026 论文与方法](../../../outputs/pa_opsd/tutor_pivot_20261217_r1/依据.md)

输入采用 tutor_admit 三轮训练前反馈与原生成编号、tutor_lineage 的固定训练池和 live3。prepare 从成功和失败轨迹提取可执行的单步动作。worker 在同一 7B 的生成循环内只接管一个已知位置，其余位置保持自由生成。audit 验证同题、同权重、同前缀并生成隐去组名的审阅请求。study 用额外整稿盲判且题号正误同句可核为主指标，按题聚类，全部 31 人纳入。此代码仅做冻结模型的因果干预，不优化权重，不改写成稿。复核输出不含上游 Content。

以下是实验命令。历史目录不可覆盖，重新运行需另建目录并核对实例绑定、域内数据与权限。接入和 API 进程用无窗口子进程。配置基于已核对的 21592，实例失效后不得照搬。仅离线重算时可从最后两个 study 命令开始并改用新的输出目录名。

```powershell
$b='outputs/pa_opsd/tutor_pivot_20261217_r1'
$m='scripts.experiments.tutor_pivot'
$h='scripts.experiments.tutor_admit'
python -B -X utf8 -m "$m.prepare" "$b/fit01_in"
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.ship" hidden "$b/fit01" start
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_pivot.py
python -B -X utf8 -m "$m.audit" "$b/audit_fit01" fit01
python -B -X utf8 -m "$h.assess" hidden "$b/dk01" judge audit_fit01
python -B -X utf8 -m "$h.progress" "$b/usage01" ledger
python -B -X utf8 -m "$m.handover" hidden "$b" check
python -B -X utf8 -m "$m.handover" hidden "$b" notify
python -B -X utf8 -m "$m.study" "$b/report01" report audit_fit01 dk01
python -B -X utf8 -m "$m.study" "$b/view01" view audit_fit01 report01
```


## 后续位置复核

[方案](../../../outputs/pa_opsd/tutor_pivot_20261217_r1/位置复核.md)。第二次作业用 fit03 标记三轮权重，不存在本实验的 fit02 运行。首轮动态和冻结共用一份权重。trace.py 提取实际前缀并验证所有历史权重。ship 按阶段将 trace_worker.py 打包为远端 worker.py。trace_audit 在 12 个实际快照、60 个相同位置读出 720 个条件概率，并核对四个 24 步快照的普通输入完整回答。compare 另算当前模型自由生成时实际抵达前文的数量。追加阶段均为前向，依赖最初的 access01 和 check01。交接命令在全部 GPU 任务完成后执行一次。

```powershell
python -B -X utf8 -m "$m.compare" "$b/split01" first report01 audit_fit01
python -B -X utf8 -m "$m.trace" "$b/fit03_in"
python -B -X utf8 -m "$m.ship" hidden "$b/fit03" start
python -B -X utf8 -m "$m.trace_audit" "$b/audit_fit03" fit03
python -B -X utf8 -m "$h.assess" hidden "$b/dk03" judge audit_fit03
python -B -X utf8 -m "$m.trace_study" "$b/report03" report audit_fit03 dk03
python -B -X utf8 -m "$m.trace_study" "$b/view03" view report03
python -B -X utf8 -m "$m.compare" "$b/actual03" second audit_fit03 report03
```



## 固定开发集可用性复核

复用 tutor_combine 的 trend01/items.jsonl，逐题核对 6 组 840 份原文与已有官方评分。generalization 按实际第一句末尾检查该动作可落在哪些回复中。exposure 再核对任意一句是否具有可查题号及正误。两项只用于检查观测范围，不用来替换官方指标或选择训练样本。无新的开发集调用。

```powershell
python -B -X utf8 -m "$m.generalization" "$b/dev01"
python -B -X utf8 -m "$m.exposure" "$b/scope01" dev01
```
