# 题号与自然首引

以当前题号与旧题编号的相对关系为干预。固定开发 140 人中 110 人有两类记录，76 个当前题。只把公开卡片输入 token 发给模型，映射表和旧标记在本地。模型从回复起点贪心生成，明确出现第一个独立方括号纯数字串、结束符或 64 个词元后停止。全程 CPU BF16 零更新，不能当作完整 Content。

[预案](../../../../outputs/pa_opsd/citation_alias_20261216_r1/预案.md) · [补充回放设计](../../../../outputs/pa_opsd/citation_alias_20261216_r1/补充核验.md) · [边界](../../../../outputs/pa_opsd/citation_alias_20261216_r1/相关工作与边界.md)

仓库根目录运行。用本机 Python，PYTHONPATH 包含项目根和 .codex_tmp/diagnosis_probe_deps。沿用 lesson_rank 的 pack01、grounded_order 清单、number_cause 的已核验基座和 grounded_opd 的 uniform 适配器，预案置于新目录 X。不要覆盖旧数据。下列为各阶段参数，生成和 SSH/SCP 经核验的隐藏入口运行。

```powershell
$k='scripts.experiments.study_cards.citation_alias'
$x='outputs/pa_opsd/citation_alias_replay_NEW'
python -X utf8 -m "$k.prepare" $x
# 在有已核验权重和环境的个人共享目录中，解包 packet.tgz 并核对 files.sha
# 只按原运行的 local_access.py 和 local_watch.py 顺序执行
# CPU forward.py probe 通过回传验证后，方可运行 CPU forward.py full
python -X utf8 -m "$k.verify" $x probe
python -X utf8 -m "$k.verify" $x full
python -X utf8 -m "$k.analysis" $x full "$x/stats01"
python -X utf8 -m "$k.audit" $x "$x/audit01"
```

原运行[本地启动](../../../../outputs/pa_opsd/citation_alias_20261216_r1/local_access.py)和[监控](../../../../outputs/pa_opsd/citation_alias_20261216_r1/local_watch.py)绑定当时实例，复跑前核对新实例，不直接使用旧端口。另复制补充核验.md 供审计留痕。verify 对短批重放、权重、提示、首个停止点和生成 token 做核查，analysis 按学生和题目配对，audit 另用发送的编号和回复重建差值并核对相同提示的历史运行。回归入口 tests/test_citation_alias_math.py。

[结果、自审与复算](../../../../outputs/pa_opsd/citation_alias_20261216_r1/结果.md) · [离线浏览](../../../../outputs/pa_opsd/citation_alias_20261216_r1/view01/首引对照.html)。运行 python -X utf8 -m "$k.view" $x "$x/view01" 构建页面并以本机 Chrome 离线逐个核对 440 条回复。
