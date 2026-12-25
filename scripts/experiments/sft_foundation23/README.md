# SFT420 轮次、诊断与首答复核

实验根目录为 [sft_foundation23_20261223_r1](../../../outputs/pa_opsd/sft_foundation23_20261223_r1/README.md)。在 D:/OPSD 工作区根运行。默认 Python 需保留断言，使用项目依赖和受信的本地资产。所有复算均从冻结资料读取，输出目录必须新建。此目录中的 GPU 和裁判脚本是本次运行记录的一部分。既有作业已收尾，复核无需再次提交。

## 使用模型

正式包 [SFT420-V4-E1](../../../outputs/pa_opsd/sft_foundation23_20261223_r1/release02/SFT420-V4-E1/README.md) 包含学情卡、诊断、LoRA、检查清单和示例。基座 Qwen2.5-7B-Instruct 与项目环境另备。使用 `deploy` 从当前题和有序历史构建公开消息。无 `--base` 时仅导出消息，在 CUDA 环境指定已核验的模型目录才生成。拒收金标、策略、教师稿及外部消息。正式评测单人贪心生成 384 词元。用尽预算且无结束符标记为截断，不返回可交付正文。在线可选的 `--retry-truncated` 重新生成并检查旧前缀，未纳入评测。

## 从原始入口追查

|步骤|模块与实际参数，省略统一的输出目录实参|核验对象|
|---|---|---|
|训练、开发数据|pack，transfer，diagnosis|pack02、transfer01、diag01。V4 420 人，A 和换稿 128 人，开发 140 人。诊断仅作外置输入|
|第一轮测量|measure V4 21592，measure A 21647|v4val01、aval01，含探针、全池无梯度复算|
|第一轮首答|readout V4 21592，readout A 21647|v4read01、aread01，重放未结束前缀，替换诊断及映射策略|
|主线与探索|series V4 21592 2 v4val01 both，series A 21647 2 aval01 both|v4cycle02、acycle01。每轮先验真短批，再重新加载父权重。V4 第四轮回传和零更新补验见 finish_v4 及 v4cycle02e4_val02|
|换稿|mixed acycle01,21647 v4cycle02,21592|mix01。首轮 V4 加 128 份复核稿|
|实际训练|rounds、train、evaluate、measure|每个阶段的 _input 和 config.json 保留实际上传代码、参数与命令。train.py 对应 V4/M，A 使用 source02 的固定文件。repack01 逐字节重建 12 个上传包|
|裁判|grade、score_queue、resume、grade_fourth|content01/calls 全程共享，先记账再请求。最后只补 V4 第四轮。final_group.json 指定该轮唯一最终目录|
|离线复核|training_receipt、loss_audit、curves、analysis、recheck、stability、pair_reports|审阅实际权重、逐词梯度、损失、逐人原文、裁判返回、按当前题配对和子组|
|证据|evidence_audit、coverage_link、teaching_signals、outcome_flags、arithmetic、math_review、math_pair、final_pairs|核对官方顺序、正误、引用覆盖、示范及首答。逐条标注由 Codex 在已知组别下排查，算式筛查不能证明整段正确|
|交付|release、verify_deploy、writer_smoke、dashboard、check_reader、word_report、word_math、closeout、catalog|完整性检查、训练和上线输入复现、实际生成抽验、网页离线核验、Word 原稿附录、作业索引|

Windows 后台作业使用隐藏的 pythonw.exe，经 scripts/experiments/harness_forward140/silent.py 传入全名模块和独立目录。远端 SSH/SCP 子进程使用 CREATE_NO_WINDOW。每次实际参数见各自 launch.json。端口仅描述此次作业，重做前需重新验证实例和设备。失联后的 resume 和 finish_v4 仅适用于本轮原始作业。评分模块会消耗已关闭的预算，不用于重算。

## 本地零调用复核

以下 PowerShell 示例在本机检查已归档结果。只读取现有权重记录、生成、评分与官方代码。先跑项目单测，再用同一组别重算各维度、失败人数和配对区间。隐藏后台入口的执行参数另见实验索引。

```powershell
$root = 'outputs/pa_opsd/sft_foundation23_20261223_r1'
$job = 'local_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$run = Join-Path $root $job
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
python -B -X utf8 -m unittest discover -s tests -p test_sft_foundation23.py -v *> "$run/tests.log"
if ($LASTEXITCODE) { throw 'tests failed' }
python -B -X utf8 -m scripts.experiments.sft_foundation23.analysis $run v4cycle02e2 v4cycle02e3 v4cycle02e4 acycle01e2 acycle01e3 mix01 *> "$run/run.log"
if ($LASTEXITCODE) { throw 'analysis failed' }
Get-FileHash "$run/summary.json","$root/compare03/summary.json"
```

裁判固定 LongTutor ba40af3b9e976f5960c42a15a645c0e9c3a7d718 原脚本，北邮 deepseek-v4-flash，温度 0，最大 2500 词元。仅报告 Content 的四项等权均值，另存 overall_score。诊断四分类离线复核。官方消息完全相同才复用评分。有缺失时保留所有人，组均值留空。

完整逐题网页的入口是 `dashboard <新目录> compare03 histCompare03 curve03 v4cycle02e4 mathPair01`，对应 reader04。mathPair01 的输入为 `math_pair <新目录> histCompare03 mathV401 mathV404`。reader03 是先交付的历史核对页，保留 Word 内的旧链接。首末轮的完整数学核对见 Word 第 36 页。两次保存凭证分别在 word01 和 word02。真实评分入口快照在 source03，现有评分模块在本轮 final_group.json 存在时直接拒绝发送。
