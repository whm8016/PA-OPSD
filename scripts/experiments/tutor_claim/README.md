# 7B 如何学会说出有记录的旧题事实

[本轮方案](../../../outputs/pa_opsd/tutor_claim_20261217_r1/预注册.md) · [目标、论文及边界](../../../outputs/pa_opsd/tutor_claim_20261217_r1/方法边界.md) · [原稿与损失词段](../../../outputs/pa_opsd/tutor_claim_20261217_r1/bank03/evidence.jsonl)

## 输入

原项目 D:/OPSD，沿用 LongTutor 固定训练池、开发集和联合 42 衍生权重。build 从 tutor_separate_20261217_r1 读取 7B 生成的 216 份原稿、实际提示、逐人标注和散列，从 tutor_lineage_20261216_r1 读取原始记录及逐批训练清单；生成锁定版 bank03。八人每人三个原始词段，旧题陈述起点相同，错误段前面可以有不同的原文。审核者决定应当强化和抑制的文字在原文中的范围，不合成学生答案。诊断金标只在本地离线读取。普通输入没有附加备课笔记。正式分组、种子、损失归约和门槛见预注册。

## 本机复核

从仓库根目录执行。所有输出目录应为空缺。下例的 recheck01 只读原归档并另写结果，不提交新任务。使用原项目 Python、torch、safetensors 和本机 tokenizer.json。重跑需换新目录。

```powershell
$m="scripts.experiments.tutor_claim"
$b="outputs/pa_opsd/tutor_claim_20261217_r1"
$env:OMP_NUM_THREADS="1"
python -B -X utf8 -m pytest -q tests/test_tutor_claim.py
python -B -X utf8 -m "$m.build" "$b/build_recheck01"
python -B -X utf8 -m "$m.diagnosis" "$b/diagnosis_recheck01"
python -B -X utf8 -m "$m.exposure" "$b/exposure_recheck01"
```

## 北邮运行顺序

这些是原运行阶段的命令记录。远端依赖原共享目录、基座、LoRA 和环境。重新提交需按项目指南先核对当前实例和绑定，保持新目录并更新阶段间依赖。不得重用历史运行目录。access01 原先核对了 short01_in 中相同的父代哈希。short01_in 未发往 GPU，因本机重复命中测试而改为 short02_in，后因首轮复现审计不通过改为 short03_in。ship hidden 在无窗口进程中复核 SSH、SCP 和 GPU，等待在先作业真正退出，上传包只带输入、预案和代码。远端 run.sh 不关机。check 阶段只验证 SSH/SCP 和环境。必须逐阶段核对输出及通过回执。训练和回传的标准流和错误流写入阶段日志。

```powershell
python -B -X utf8 -m "$m.build" "$b/bank03"
python -B -X utf8 -m "$m.plan" "$b/short03_in" short
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.ship" hidden "$b/short03" start
python -B -X utf8 -m "$m.audit" "$b/audit_short03" short03
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights03" short03 live
python -B -X utf8 -m "$m.weights" "$b/check_short03" weights03 short03
```

loss.py 与 worker.py 是实际训练实现。engine.py 复用 tutor_transfer 归档，加权前向直接调用 tutor_transfer/learn.py 的 forward。生成用 eval、贪心解码，恢复 12 人，诊断只核对原有字段。更新用 train、梯度检查点、零 dropout。标签末端左侧填充 −100。主前向输入排除最后一个标签，取末尾词段宽度的 logits 预测下一词。实际短批与每臂第一步还用完整词段输入，丢弃最后一个 logit 检查移位。审计按取回的原始词元、归约、梯度和权重核对。

## 正式试验

短批产物权重校验通过后，plan 检查正式轮和短批的程序、预案、父代及输入哈希。每轮 8 人，前 80 词元仅用于重新核对经验。以部署消息从头生成的完整稿件另存，各组均无后处理。GPU 仅用公开预测。diagnosis01 的逐人金标与核算在本地，不进入归档上传包。

```powershell
python -B -X utf8 -m "$m.plan" "$b/fit02_in" fit
python -B -X utf8 -m "$m.ship" hidden "$b/fit02" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit02" fit02
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights04" fit02 live static pool ce
python -B -X utf8 -m "$m.weights" "$b/check_fit02" weights04 fit02
python -B -X utf8 -m "$m.handover" hidden "$b" notify
python -B -X utf8 -m "$m.trajectory" "$b/trajectory01" fit02
python -B -X utf8 -m "$m.blind" "$b/blind01" fit02
```

handover 核对已取回的结果摘要、远端任务与队列，满足空闲条件才提醒用户停止并释放，无自动关机。blind 只根据分区、学生和完整原文去重，先随机打乱再按学生编号展示。读 blind.jsonl 和 people.jsonl，结合开发核算.md 与上次复核口径，为每份稿写入 claim_marks.json 的标号、代码和理由。不要在遮组标注完成前查看链接表。状态文件和模型指纹分别在各次 returned.json、result/config.json、result/done.json 及远端回传的各模型 receipt 中。全程不请求语义评分。

```powershell
python -B -X utf8 -m "$m.score" "$b/score01" fit02
python -B -X utf8 -m "$m.view" "$b/view01" fit02
```

score 读取原始 blind01 和 claim_marks.json。另行复算时替换每条命令首个输出目录参数，view 默认读取 score01。历史标签未经模型改写或补全。所有材料只用于预实验。

初次运行 short02 和 fit01 使用原归档中的 worker.py。fit01 复算 drift01 时执行 python -B -X utf8 -m scripts.experiments.tutor_claim.drift outputs/pa_opsd/tutor_claim_20261217_r1/drift_recheck01。它有前两步不一致的问题，未用于教学评估。重新运行先以 short03 做短批，再用 fit02 正式训练。首轮状态共同，static 和 shadow 从 live 的前两步继承。影子组仅重放冻结步骤用于检验可复现性。审计在内存中将真实共同两步计入两条路径，未向原始日志补写重复步。

## 正式结果与追加复核

[结果与两名退步学生](../../../outputs/pa_opsd/tutor_claim_20261217_r1/结果.md) · [152 份原文](../../../outputs/pa_opsd/tutor_claim_20261217_r1/view01/逐人核对.html) · [审阅回执](../../../outputs/pa_opsd/tutor_claim_20261217_r1/审阅.md)

以下命令从 fit02、trajectory01、score01 及其原有材料独立复算，另写输出。recheck 检查共享状态和重放，paired 分析同人得失，scope 用揭组后的逐句复核标注检查动态信号覆盖，只适用于该次原稿。score_recheck01 已复算，示例改用新目录。

```powershell
python -B -X utf8 -m "$m.recheck" "$b/recheck02"
python -B -X utf8 -m "$m.paired" "$b/paired02"
python -B -X utf8 -m "$m.scope" "$b/scope02"
python -B -X utf8 -m "$m.score" "$b/score_recheck02" fit02
```
