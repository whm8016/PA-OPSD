# 时间表达与历史题号

[实验目录](../../../outputs/pa_opsd/time_binding_20261216_r1/) · [探针](../../../outputs/pa_opsd/time_binding_20261216_r1/探针结果.md) · [训练设计](../../../outputs/pa_opsd/time_binding_20261216_r1/预案.md)

从项目根目录用 Python 模块 `scripts.experiments.study_cards.time_binding.<入口>` 启动。运行目录固定在 `outputs/pa_opsd/time_binding_20261216_r1`。下列名称对应本次归档，已存在的输出不可复写。重做实验另设 BASE、实例核对和新目录，保持同一组输入散列与预案。

| 入口及参数 | 输入与产物 |
|---|---|
| pack probe_panel01 | 上一轮 math_weight 的 clockpanel01 公开原卡。四份逐人消息和实际词元，保留采样清单 |
| probe_stats probe_stats01 probe01 | 前向和短生成回执，对位实测开头及单词概率 |
| probe_detail detail01 | 按人和当前题号重抽对照位置差，种子 1216 |
| panel panel01 | 核对联合 42 的原始训练词元，打包 42 人、140 人和四份 26 人输入 |
| audit audit_smoke01 smoke01 | 两组各真更新一步后，本地验签、复算权重位移、梯度与实际自由输出 |
| audit audit_fit01 fit01 | 每组重新起步各 11 步，复算首步一致性和全部观测 |
| compare compare01 fit01 audit_fit01 | 对照同批联合 42，配对原卡和交换卡，写入全分母逐人输出与区间 |
| review review01 compare01 | 由本地数据渲染时间与题号.html，单个文件离线查看 |

GPU 在已核验北邮端运行，先按接入指南核验实例。本轮复用了 tutor_inherit.access 的 hidden 模式以及 tutor_repair 的基础装载和生成实现。Windows 用隐藏窗口启动并重定向两路日志，ship 的 hidden 模式创建无控制台进程，内部 SSH 与 SCP 都无窗口。示例调用格式为 `python -X utf8 -u -m scripts.experiments.study_cards.time_binding.ship hidden outputs/pa_opsd/time_binding_20261216_r1/check01 check`。依次为 check01 check、probe01 start、check02 check、smoke01 start、本地短批审阅、fit01 start。start 已含轮询和回传，watch 只接续已有 PID。每步均保留本地日志，远端 run.sh 禁用自动关机。回传核验后 handover 检查空闲和队列，只有核对通过才提醒用户自行停止和释放。

探针由 time_probe.py 启动，两个已训练检查点分别复原，无更新。learn.py 的两组训练共用同一联合 42 起点。只对第四个词元和引用结尾实施直接监督，目标从公开卡计算。没有金标、教师 KL、裁判调用或封存集。短生成固定贪心 16 个新词元，比较四份输入时批次固定在相同的 26 人。原卡对照保持相同 140 人、顺序和批次。不把短开头指标当作官方 Content，也不以原文后处理改写输出。

本地测试用 `python -m unittest discover -s tests -p test_time_binding_1216.py`。核对页面用 `node scripts/experiments/study_cards/time_binding/test_review.js <归档>/review01/时间与题号.html <归档>/compare01/dev.jsonl <归档>/compare01/paired.jsonl`。

附加核对用 `recheck recheck01 compare01` 从方括号原文重算并宽松匹配任意位置的“刚才”。用 `earlier earlier01 compare01` 核对旧 192 词元原稿与原卡 16 词元输出，区分引用提前和旧稿中未首引正确的样本。两者都只读归档，不重新评分。

## 完整回答
[全文预案](../../../outputs/pa_opsd/time_binding_20261216_r1/全文预案.md) · [具体知识点核对](../../../outputs/pa_opsd/time_binding_20261216_r1/相关性核对.md) · [检索补位](../../../outputs/pa_opsd/time_binding_20261216_r1/检索补位预案.md)

模块前缀同上。full_panel full_panel01 只打包 140 张原卡及输入词元，不发送标签或旧稿。ship 原隐藏模式先 check03 check 核对两个已训练适配器，再 full01 start 调用 complete.py，先短批再正式，两个适配器都无更新。snapshot hidden snapshot01 在首组完成后核验已落盘文件，回传整包后再核一次。probe 开头实验与完整回答使用各自独立目录。完成后 handover hidden 跟实验目录和 notify 检查空闲。

下列为本机复核顺序。所有目录均为本次留痕，复跑改用新目录。数学读出由 readout 包装既有 dual_transfer CPU 实现，关闭 CUDA、离线加载、ONEDNN 和 DNNL 原语缓存均为 16。先做 7 稿探针并核对旧锚点，新增回答按同一学生和全文哈希复用已核验的读出。仅 86 个纯文字样本。用于定位，不代替官方 Content。

~~~text
selection selection_base01 base
increment fixed_read01 fixed
readout math01 fixed_read01
relevance limits03 limits
repair repair02
repair repair_eval01 repair02
full_audit audit_full01 full01
increment mixed_read01 mixed
readout math01 mixed_read01
increment full_math01 compare fixed_read01 mixed_read01
diagnose diagnosis_full01 full01
selection selection_full01 audit_full01
relevance relevance_full01 audit_full01
full_clock clock_full01 audit_full01
claims claims01 audit_full01
full_view full_view01
freeze_eval model_queue01 full01 audit_full01
grade --check
~~~

补位分支仅读公开历史，先封存候选再用旧参考核查。未用补位卡生成教学内容。诊断复核仅使用原稿中已有的预测和本地四分类参考。freeze_eval 重读同人同文旧队列和失败，grade 的 --check 只使用合成假响应，真实提交须另有本轮明确授权。测试脚本为 tests/test_time_full_1216.py 和本目录 test_full_view.js，后者依次传入 HTML 与 audit_full01/paired.jsonl。
