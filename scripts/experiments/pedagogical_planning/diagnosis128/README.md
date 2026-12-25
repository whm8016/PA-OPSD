# Qwen 128 人纯 SFT 对照与诊断复核

[运行归档](../../../../outputs/pa_opsd/pedagogical_planning/diagnosis128_20261220_r1/) · [约定](../../../../outputs/pa_opsd/pedagogical_planning/diagnosis128_20261220_r1/对照约定.md) · [上轮同一名单](../../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json)

在 D:/OPSD 运行。使用项目 Python，启动解释器前固定 PYTHONHASHSEED=0。GPU 入口需用 Windows 的 subprocess.CREATE_NO_WINDOW 静默进程，SSH/SCP 使用已有 qwen_md.job.remote。北邮端口和卡号随实际实例重新核对。命令为历史复现说明，目录禁止覆盖，再跑应同时改 ROOT 和检查项所指的上轮路径。运行标签不是模型超参数。

```powershell
$env:PYTHONHASHSEED='0'
$md='scripts.experiments.pedagogical_planning.diagnosis128'
python -B -X utf8 -m "$md.run" short01 short
python -B -X utf8 -m "$md.control" accept01 audit short01
python -B -X utf8 -m "$md.control" smoke01 serve short01 accept01
python -B -X utf8 -m "$md.control" smokeread01 read smoke01
$env:TUTOR_CLAIMS_PORT='21592'
python -B -X utf8 -m "$md.run" short04 short
python -B -X utf8 -m "$md.after" after04 short04 accepted02 generate02 score02 compare02
python -B -X utf8 -m "$md.state" state01
python -B -X utf8 -m "$md.paired" baseline01
```

run 仅用 structure128 的 data02/train.json，验证和 learn01 的末 128 行逐 token 一致，学完整英文键 JSON。加载原始 Qwen2.5-7B-Instruct NF4，冻结基座，更新 LoRA。训练总损失为各字段 CE 在本字段 token 内取平均后乘原系数。有效首词权重还取决于标签分词长度。短批四人核对梯度方向与参数重载。after 等待成功回传，再依次审计、跑原始 140 人推理、复用 score.check 离线复核、按题号聚类配对。保留原始失败，四类与含空预测并集分别计数。上游 ba40af3，原版推理 max_tokens 3000，temperature 0。未走 Content 或裁判。state 使用第一路已存的历史前缀，严格早于当前时刻。相关取任一知识标签重合，另记末级相同及整条路径相同。这是描述性统计，不能据此编造个体错因。

## 机制检查

```powershell
python -B -X utf8 -m "$md.probe" prep01 joint dev local
python -B -X utf8 -m "$md.probe" prep02 joint fit local
python -B -X utf8 -m "$md.probe" cache02 joint dev short
python -B -X utf8 -m "$md.readout" probe_accept01 cache02
python -B -X utf8 -m "$md.probe" joint_dev01 joint dev full
python -B -X utf8 -m "$md.readout" joint_read01 joint_dev01
```

probe 支持 base、plain、joint 及 fit、dev。short 只比较两个最长输入的前缀缓存与直接前向，full 固定训练 128 或开发 140。模型 BF16 冻结，末词后读取四个诊断首词及全词表最高项。概率在四项内归一，若分数完全并列按 LABELS 原顺序取首项并标记次数。该读出没有 vLLM 的 JSON 约束和重复惩罚，另核对原版逐字前缀一致率。不得当成正式生成。train 的 own 为金标 Memory，dev 的 own 将模型的 Memory 答案按训练格式重排。无效输出用三空答案做干预，原评测始终保留空诊断。gold 只替换 Memory，不含诊断金标或解释。empty 把三答置空，first 直接前置诊断键。state 补严格时间间隔与相关答题统计，swapped 只在同题内轮换这段统计，单人题不变。math 给出按知识点与时间选出的两条成功旧题和比较问题，不能称为核准数学关系。both 组合两者。verified 只在训练侧追加 transfer420 已核验的共享推理及差异。检查每份输入及结果见各子目录。无对外语义评测，封存集关闭。

脚本角色与执行状态以归档内各目录 status、returned.json 和审阅报告为准。local 仅构造输入。短批与机制复核不可用于挑选开发题。后续 OPSD 使用固定教师 V3，经验从训练侧归纳并做学生与题目隔离验证。

## 2026-12-21 续接

纯 SFT 的有效权重来自 plain02。short04 和 after04 是两个静默进程。after04 执行 accept04、plain02、accepted02、generate02、score02、compare02。旧的 plain01 在 21647 中断，不能用于比较。两个已登记的端口对应本轮特定卡 UUID。新端口需先核准 SSH 和 UUID，旧编号不能直接套用。Windows 的 launch 入口保持 CREATE_NO_WINDOW。所有只读评分和本机分析都用独立标签。

```powershell
python -B -X utf8 -m "$md.trace" trace01
python -B -X utf8 -m "$md.probe" joint_fit01 joint fit full
python -B -X utf8 -m "$md.readout" joint_trainread01 joint_fit01
python -B -X utf8 -m "$md.probe" plain_dev01 plain dev full
python -B -X utf8 -m "$md.readout" plain_read01 plain_dev01
python -B -X utf8 -m "$md.signal" signal01 joint_fit01 joint_dev01
python -B -X utf8 -m "$md.signal" signal02 plain_dev01
python -B -X utf8 -m "$md.transfer" transfer01
python -B -X utf8 -m "$md.verify" verify01
python -B -X utf8 -m "$md.prior" prior_prep02 local
python -B -X utf8 -m "$md.prior" prior_short01 short
python -B -X utf8 -m "$md.after" follow01 prior_short01 prior_audit01 prior_dev01 prior_score01 prior_compare01
```

follow01 只确认完成了短批、prior_accept01、prior_smoke01 和 prior_smoke_read01。prior01 回传前失联，未确认是否训练，未出分。重连优先检查 ~/opsd-bupt/runs/diagnosis128_20261220_r1/prior01 的 run.log、exitcode、return.sha、result/snapshots.jsonl 和 snapshots/，不要无条件再次启动。若有成功包先收回验证。若仅有已验证的完整断点，DIAG_RESTART 指向本地已回传的 pt，DIAG_RESTART_SHA 取远端快照清单的 SHA-256，新目录用 prior full 恢复。没有完整断点且确认已停才从初始基座重新跑。断点重载未实测。完成时用 control audit、control serve、control read、paired 和 facts 对相同 140 人处理。facts 仅核对规定措辞中的统计、间隔和成功引用，不判数学解释。当前没有新语义评测或 OPSD 训练结果。

## 12 月 21 日恢复结果

00:52 检查 21592 更换后的卡号和原作业。prior01 远端只有排队记录，未写训练产物。prior02 和 prior01 的 payload/config.json 哈希相同，重新由基座训练。验证 32 次更新后部署。正式推理文件和上游代码与原基线逐件核对，验证 560 个预测。f1_score 和 confusion_matrix 只作独立验分，未拟合任何分类器。

```powershell
python -B -X utf8 -m "$md.prior" prior02 full
python -B -X utf8 -m "$md.after" follow02 prior02 prior_audit02 prior_dev02 prior_score02 prior_compare02
python -B -X utf8 -m "$md.facts" facts01 prior_dev02
python -B -X utf8 -m "$md.transfer" transfer02
python -B -X utf8 -m "$md.verify" verify02
python -B -X utf8 -m "$md.probe" prior_probe01 prior dev full
python -B -X utf8 -m "$md.readout" prior_read01 prior_probe01
```

prior_probe01 的事实干预在冻结权重上进行，使用本人模型生成的 Memory。facts_only 在 reason 内填严格早于本题的相关题正确次数、总次数和间隔，wrong_facts 在同题内轮换这些事实。原模型在有效输出中没有把 reason 放在 diagnosis 前，所以 generated_reason 和 corrected 均为空理由，无法直接纠正模型主动写在前面的数字。两者不能作为“模型的原始统计已正确”的证据。干预不回写原文。

### 证据前置组最终复核

```powershell
python -B -X utf8 -m "$md.signal" signal03 prior_probe01
python -B -X utf8 -m "$md.swap_audit" swap_audit02
python -B -X utf8 -m "$md.handover" hidden release01
```

swap_audit01 初验统计变化，swap_audit02 解码实际前缀核对本人 Memory 和同题学生统计，按题号配对重抽。上述为已用目录，重做时另取新名。handover 只用于对应实例和归档的交接检查。[最终结果](../../../../outputs/pa_opsd/pedagogical_planning/diagnosis128_20261220_r1/最终对照.md)。
