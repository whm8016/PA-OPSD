# 换批量后，训练带来的得失能复现吗？

[固定预案](../../../../outputs/pa_opsd/batch_cross_20261217_r1/预案.md) · [短批](../../../../outputs/pa_opsd/batch_cross_20261217_r1/audit_smoke01/verified.json) · [前文核对](../../../../outputs/pa_opsd/batch_cross_20261217_r1/reach01/stats.json)

从仓库根目录运行。沿用原工程 Python 环境、tokenizers、NumPy 和固定词表。输出为 outputs/pa_opsd/batch_cross_20261217_r1。归档拒绝覆盖，每次复跑新建目录和阶段。下列为原执行顺序。北邮脚本只用于已核验的 21592 实例，换实例先按平台接入指南复核。check01 在实际隐藏进程中检验 SSH、SCP、基础权重和已训练适配器。

~~~powershell
$m='scripts.experiments.study_cards.batch_cross'
$r='outputs/pa_opsd/batch_cross_20261217_r1'
Start-Process -WindowStyle Hidden -FilePath (Get-Command python).Source -ArgumentList "-X utf8 -u -m $m.ship hidden $r/check01 check" -Wait -RedirectStandardOutput "$r/check01.check.log" -RedirectStandardError "$r/check01.check.err"
python -X utf8 -m "$m.panel" panel01
python -X utf8 -m "$m.reach" reach01
python -X utf8 -m "$m.anchors" anchors02
python -X utf8 -m "$m.natural" natural01
~~~

同上隐藏入口依次用 smoke01 start 和 fit01 start，逐次确认返回包与本地 audit。只做冻结推理，不训练。fit01 依赖通过的短批，实际每组 9 批，最后 12 人。监控中断后有 launch.json 用 watch 继续。handover hidden 后面跟目录和 notify，在远端回传核验完毕后检查进程和队列。脚本不关机。

~~~powershell
python -X utf8 -m "$m.audit" audit_smoke01 smoke01
# 完整生成及回传后
python -X utf8 -m "$m.audit" audit_fit01 fit01
python -X utf8 -m "$m.compare" compare01
# 先对匿名稿作数学核查，保留人工判读 marks.json，再执行复算
python -X utf8 -m "$m.results" results01
~~~

panel 仅打包 pivot_math 的固定公开消息、词元、样本顺序和预测诊断。批 4 旧答来自 grounded_opd 的 uniform 和 pivot_math 的 binary。批 16 对照来自本次交叉复跑。tutor_lineage/capture01 的父代旧记录只作一致性核对。两批量都是贪心生成、上限 192、左填充。诊断离线按四类完整核对。P 表示当前题有正确的具体推进，E 有数学错误，D 已直接代答，U 关键歧义或无法判断。先判 E，再判 D、U、P。读出 86 名文字题的两次均可行、固定批量的训练得失和双向交集。54 人有图片占位符，只做旧题号等核对。不得把本地检查称为 Content。

anchors 与 natural 是独立的训练集材料准备。前者只保留人工核实数学片段在原始采样序列中的边界。anchors01 首次对两个变量开头的词元边界未包含空格，断言中止，修正后 anchors02 通过。后者对齐真实改动位置，不重分词原始历史稿。两者均未发往本次评测，也未进行参数更新。

## 逐条验证和离线浏览

~~~powershell
python -X utf8 -m "$m.verify" verify01
python -X utf8 -m "$m.view" view01
node scripts/experiments/study_cards/batch_cross/verify_view.js "$r/view01/批量与纠错.html"
~~~

[复核结果与局限](../../../../outputs/pa_opsd/batch_cross_20261217_r1/结果.md)。verify 从四份原始输出、历史稿与本轮隐去组名的判读记录重建标签，检查同文一致性及两种批量下都出现的正误改变。view 仅从本地原稿和公开历史生成离线网页。页面测试以 Node 模拟 DOM 检查 10 项筛选、搜索和翻页。

## 下一轮训练前的本机检查

~~~powershell
python -X utf8 -m "$m.spans" spans01
python -X utf8 -m "$m.test_loss" cpu01
~~~

输入 natural01、anchors02、旧采样原稿及上轮订正稿。spans01/repair.jsonl 与 keep.jsonl 分别是 16 人 115 和 16 人 190 个词元。下次用此版本。cpu01/grad.jsonl 是两个系数下的 64 份模拟梯度。当前 objective 复用 pivot_math.learn.objective，本机按包导入。若以后单独上传，应将经哈希核验的该文件以 pivot_loss.py 放在同目录。此处尚无 7B 训练入口，批量交叉推理入口不使用这些数据。
