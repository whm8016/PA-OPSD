# 同一个数学步骤上比较两种训练目标

[预案](../../../../outputs/pa_opsd/pivot_math_20261217_r1/预案.md) · [原卡复核口径](../../../../outputs/pa_opsd/pivot_math_20261217_r1/复核口径.md)

从仓库根目录运行。输入为 tutor_replay_20261216_r1/input01 的 43 条训练订正、38 条开发订正和 evidence_gate_20261216_r1/full_panel01 的固定开发原卡。panel.py 中的替换表按源文件顺序编号，强制校验源哈希和两种文本在真实分词下的单词元差异。输出目录为 outputs/pa_opsd/pivot_math_20261217_r1。已有的运行不得覆盖。重做全流程请配置独立的批次目录，下面给出原运行的阶段名。

~~~powershell
$m='scripts.experiments.study_cards.pivot_math'
$r='outputs/pa_opsd/pivot_math_20261217_r1'
python -X utf8 -m "$m.panel" panel01
python -X utf8 -m "$m.overlap" overlap01
python -X utf8 -m "$m.test_cpu" cpu01
~~~

北邮接入沿用已核验的个人 n1 实例和既有 transfer.py。重新连接先按平台指南核对端口及权重。Windows 每次用隐藏进程运行一个阶段，外层重定向标准输出和错误，ship.py 又以 CREATE_NO_WINDOW 启动实际 SSH 和 SCP 所在进程。下例只执行环境核验。设备检查后依次为 smoke01 start、audit_smoke01、fit01 start、audit_fit01。启动端守候显卡空闲、记录回传校验和，监控断开后已有 launch.json 时用 watch 单独恢复。禁止重复 start。

~~~powershell
Start-Process -WindowStyle Hidden -FilePath (Get-Command python).Source -ArgumentList "-X utf8 -u -m $m.ship hidden $r/check01 check" -RedirectStandardOutput "$r/check01.check.log" -RedirectStandardError "$r/check01.check.err" -Wait
python -X utf8 -m "$m.audit" audit_smoke01 smoke01
# 通过短批后单独启动正式训练并等待回传
python -X utf8 -m "$m.audit" audit_fit01 fit01
python -X utf8 -m "$m.compare" compare01 audit_fit01
python -X utf8 -m "$m.freeze_eval" model_queue01 fit01 audit_fit01
~~~

learn.py 在远端加载联合 42，复用已核对版本的 engine 和 task。每次训练只更新 default LoRA。监督位置是订正段的全部词元以及其中一个正误不同的位置。已生成前缀仅用于条件化。短批保留同题移位和逐个位置梯度。两组输入、优化器和输出预算相同。每次验证以官方公开消息重新生成，开发订正只用于无梯度辅助读出。audit.py 对每个参数重算差值，核对梯度、重载输出、题目和诊断。compare.py 输出带有组别的逐人明细和不带组别的审阅稿。freeze_eval.py 只建立本地复用索引及待评清单，不会调用服务。语义评分须等本轮另行授权。

## 本地审阅与交付

[结果及审阅](../../../../outputs/pa_opsd/pivot_math_20261217_r1/结果.md) · [原文筛选页](../../../../outputs/pa_opsd/pivot_math_20261217_r1/view01/数学纠错得失.html)

~~~powershell
python -X utf8 -m "$m.direction" direction01 compare01
python -X utf8 -m "$m.labels" labels01
python -X utf8 -m "$m.rest" rest01
python -X utf8 -m "$m.overall" overall01
python -X utf8 -m "$m.stable" stable01
python -X utf8 -m "$m.view" view01
node "$b/verify_view.js" "$r/view01/数学纠错得失.html"
~~~

上面最后一行的 $b 指 scripts/experiments/study_cards/pivot_math。labels.py 和 overall.py 的常量分别来自对已隐藏组名稿件的单人阅读。脚本只核对哈希、映射及统计，不能用来自动给新稿评分。direction.py 在题号层面重抽。stable.py 是看过初步结果后的敏感性分析。verify_view.js 用 Node 的模拟文档检查交互分组和索引。回传后用 handover hidden 加目录和 notify 参数，先核验远端产物与其他任务。
