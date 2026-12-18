# LongTutor 真实失败引出的备课可见范围对照

[运行与结果](../../../outputs/pa_opsd/tutor_separate_20261217_r1/结果.md) · [预先方案](../../../outputs/pa_opsd/tutor_separate_20261217_r1/预注册.md) · [复核标准](../../../outputs/pa_opsd/tutor_separate_20261217_r1/复核口径.md)

目标是检查新旧题的信息干扰是否能通过限定备课可见输入缓解。实现了教师侧的零更新析因试验。没有新增训练、裁判、封存读出、学生继承或自动生成技能。使用既有 tutor_lineage 的 panel01、fit01，tutor_transfer 的 capture02、phase01，tutor_branch 的 source01、probe01 及 sample.py 所列排除清单。运行目录均位于 outputs/pa_opsd。依赖原归档、项目 Python 和本地 Qwen tokenizer。

## 本机复算

在 D:/OPSD 下执行。所有写入目标目录须此前不存在。重新评分只读取已锁定的 lesson_marks.json 和原盲稿映射，sensitivity 和 view 默认读归档的 score01。可比较新旧 items.jsonl 哈希。没有网络访问。

```powershell
$b="outputs/pa_opsd/tutor_separate_20261217_r1"
$m="scripts.experiments.tutor_separate"
python -B -X utf8 -m pytest -q tests/test_tutor_separate.py
python -B -X utf8 -m "$m.sample" "$b/sample_recheck01"
python -B -X utf8 -m "$m.sources" "$b/sources_recheck01"
python -B -X utf8 -m "$m.targets" "$b/targets_recheck01"
python -B -X utf8 -m "$m.overlap" "$b/overlap_recheck01"
python -B -X utf8 -m "$m.audit" "$b/recheck_probe01" probe01
python -B -X utf8 -m "$m.audit" "$b/recheck_trial01" trial01
python -B -X utf8 -m "$m.score" "$b/score_recheck01" recheck_trial01
python -B -X utf8 -m "$m.sensitivity" "$b/sensitivity_recheck01"
python -B -X utf8 -m "$m.changes" "$b/changes_recheck01"
python -B -X utf8 -m "$m.view" "$b/view_recheck01"
python -B -X utf8 -m "$m.receipt" "$b/receipt_recheck01"
Get-FileHash "$b/score01/items.jsonl","$b/score_recheck01/items.jsonl"
```

## 原始执行次序

下列命令描述原运行，依赖当时用户确认的北邮实例、共享目录和校验值。禁止覆盖同名结果。再次执行先按接入指南核对当前实例、绑定和新目录。每阶段须查看日志和回执，遇到异常停止推进。hidden 启动无窗口进程。最后的 notify 检查回传与队列并按约定提醒停止释放，不会代用户操作网页。

```powershell
python -B -X utf8 -m "$m.sample" "$b/sample01"
python -B -X utf8 -m "$m.sources" "$b/source01"
python -B -X utf8 -m "$m.plan" "$b/probe01_in" probe
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.ship" hidden "$b/probe01" start
python -B -X utf8 -m "$m.audit" "$b/audit_probe01" probe01
python -B -X utf8 -m "$m.plan" "$b/trial01_in" trial
python -B -X utf8 -m "$m.ship" hidden "$b/trial01" start
python -B -X utf8 -m "$m.audit" "$b/audit_trial02" trial01
python -B -X utf8 -m "$m.handover" hidden "$b" notify
```

worker.py 由 run.sh 在北邮导入核验过的 engine。每名学生有四份独立备课记录，先统一生成再共享。最终输入和输出分别存 teacher.jsonl 和各组文件。probe01 的 original.jsonl 用于复现。audit 逐项检查原始 token、冻结、同题可见消息、笔记拼接方式、哈希与长度，按学生随机打乱组别、同人同文合并。盲读时只显示 blind.jsonl 及 panel.jsonl 的题目和历史。先根据复核口径标记每个稿号和理由，再用 score 关联 links.jsonl 展开分母，保存汇总和逐人得失。score 的 template 仅为旧工具的引用模式匹配，不参加合格判定。通过与否依预注册，sensitivity 只做描述性核验。

sample 的 alltext 仅表示无 image_ 标志。fit_seen 只检查当前题是否出现在 live 三轮输入的任一可见位置，不涵盖基座预训练、联合 42 训练和外部实验。overlap 补查学生身份、时间和筛查与复核间的历史交叉。数学核对表不上传。
