# LongTutor，同一起点去掉开头加权，再加反馈

**2026-12-21 用户要求本轮训练后暂停。** 以[阶段记录](../../../outputs/pa_opsd/main24_20261221_r1/结果.md)为准。下方命令描述完整预案，未全部执行。不得据此自动续跑。局部组没有提交北邮，经验组只有 4 人技术前向，正式队列已撤。整稿反馈权重与包含开发回答的完整回执须分开核对。

依据[开题报告最终版](../../../docs/开题报告最终版.docx)的研究一和研究二。[实验目录](../../../outputs/pa_opsd/main24_20261221_r1/)保存每一次尝试和校验。所有命令在 D:\OPSD 运行。以下数字是归档编号，重复时使用空目录新编号。已有清单不覆盖，封存集关闭。

## 对照

|名称|已有学生权重以后的 128 人训练|学生部署输入|
|---|---|---|
|M0|停止在 420 SFT 再联合 420 的第 42 号种子快照|当前题、学情卡、外置诊断和策略|
|M1|同一批示范的整稿交叉熵|同上|
|M2|原示范 CE 和沿当前学生稿的教师正向 KL 各半，KL 前八位三倍|同上|
|M2r|仅在跨设备首批不一致时执行，原 M2 配方在本机复现|同上|
|M2u|只把本阶段 KL 位置改为等权|同上|
|M3|在 M2u 的教师备课后附同一人的旧稿纠错依据|同上|
|M4|保持 M3 的教师材料，优先只对当前学生答复中定位到的片段做 KL，未命中回退整稿|同上|
|M5|单独在训练池验证一条跨学生经验，快循环不更新任何参数|试用时另看普通提醒或同长度经验，正式部署无经验检索|

研究一始终训练第一轮教学正文，不训练动作分类。局部 KL 只用于比较监督位置。研究二的父代与筛选、验收按[经验筛选约定](../../../outputs/pa_opsd/main24_20261221_r1/经验筛选约定.md)区分。无独立验收时保留父代。

## 数据与执行

- 复用 [B02 实际输入及训练入口](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/b02/payload/)。学生起点和固定教师分别见 [联合 42](../../../outputs/pa_opsd/grounded_opd_bupt_20261215_r1/uniform/adapter/) 和 [SFT420](../../../outputs/pa_opsd/matched420_bupt_20261215_r1/sft420/adapter/)。模型为 Qwen2.5-7B-Instruct 的 NF4 双重量化。脚本按文件散列、版本、题序和实际输入验证，不使用桌面凭据。
- 先读 [预案](../../../outputs/pa_opsd/main24_20261221_r1/预案.md)、[反馈约定](../../../outputs/pa_opsd/main24_20261221_r1/反馈与位置约定.md) 和 [本机执行补充](../../../outputs/pa_opsd/main24_20261221_r1/本机执行补充.md)。固定 420 人训练池内 128 人，57 道不同当前题。正式读出开发 140 人，92 道不同当前题。不同组独立重置，4 人一批，32 步，AdamW，学习率 5e-5，种子 42。技术批 4 人，不作效果。训练时学生采样上限 192、温度 0.8、top-p 0.95。生成开发回复时贪婪解码，批量 4，上限 192。
- 冻结计划和两份输入清单已分别保存在 plan.json、feedback01、experience01。反馈程序取 63 份历史标记和数学批注 math.tsv，与真实采样 token 对齐。改正依据由 Codex 从现有材料整理。新增 DK 用量为零。旧示范沿用 115 份 DK 正文和 13 份旧回退。备课不给学生。经验在历史题族及旧题交叉检查后才纳入主比较。
- 代码复用原训练包，控制器、位置权重审计、纠错批注、局部定位和经验检验为本项目实现。[论文与实现边界](../../../docs/LongTutor_主方法与论文实现对照_20261221.md)另有说明。复用的 MLP 分块辅助函数与教学动作无关。

## 本轮正式路线

北邮恢复后沿用原 4090 D 训练环境。启动前看[重新接入和旧任务状态](../../../outputs/pa_opsd/main24_20261221_r1/北邮恢复.md)。原始指纹和计划不改，rejoin.py 把二次启动的任务绑定到重新核过的 21647 实例。运行前必须核对平台分配的端口和实际显卡，下面是本轮记录。具体身份失效时不得直接照抄提交。隐藏控制器执行 SSH/SCP，检查发包、权重及基座散列、显卡锁、队列和回传。只使用用户管理的北邮 GPU。每组先执行一次真实短批及重载验证，接着重新加载原始权重开始正式运行。

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.rejoin check
python -B -X utf8 -m scripts.experiments.main24.rejoin runs equal_smoke02 equal_fit02 feedback_smoke02 feedback_fit02 local_smoke02 local_fit02
python -B -X utf8 -m scripts.experiments.main24.boundary boundary01
python -B -X utf8 -m scripts.experiments.main24.history_scores prior01
~~~

等权组首批复现原先 4 份在线采样、交叉熵、直接交叉熵梯度与原公式 KL，更新前开发读出逐词相同。因此沿用旧 M2 的正式实验作对照，不额外复训 M2r。二次核对时，原始 M0、M1、M2 的原文和新组一起混排，原评分和原读稿独立保存。本轮重读标记后缀 b 不代表新模型。两轮使用相同型号显卡，不能据首批相同断言更换设备后所有位置逐位一致。

研究二只加载等权正式组的 32 步快照，沿用已核对的三种提示和生成循环。remote_fast.py 复用固定教师前向的初始化和训练包中的推理函数，实际学生按导出的张量和配置散列校验。技术批和正式前向均无梯度、无优化。结束时先核实本轮任务、其他队列与实际占用再提示用户释放，代码不接管实例。

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.rejoin runs fast_smoke02 fast_fit02
~~~

## 准备与测试

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.analyze origin origin01
python -B -X utf8 -m scripts.experiments.main24.baseline baselines01
python -B -X utf8 -m scripts.experiments.main24.cpu_audit start technical04
python -B -X utf8 -m scripts.experiments.main24.evidence evidence01
python -B -X utf8 -m scripts.experiments.main24.material material01
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_main24.py tests/test_main24_feedback.py tests/test_main24_desk.py tests/test_main24_fast.py tests/test_main24_offline.py tests/test_main24_receipts.py tests/test_main24_replay.py tests/test_main24_rejoin.py
~~~

## 旧连接和本机尝试

下面保留旧入口作为审计记录。旧任务只排队，实例已变更。旧端口或 UUID 变更时先核对新实例，不能直接重发。

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.start check access01
python -B -X utf8 -m scripts.experiments.main24.start probe probe_smoke01 probe_fit01
python -B -X utf8 -m scripts.experiments.main24.start run equal_smoke01 equal_fit01
~~~

本机仅在断连后使用。隐藏入口、同机互斥锁和接电检查位于 desk.py。每组先验收技术批，正式阶段从原起点重新开始。M3 和 M4 必须先取得完整的教师前向技术回执。旧权重对照只有满足跨机差异条件才会启动。自进化检查依赖已核验的等权学生。下列命令给出调用方式，运行状态按回执判断。

本机等权技术批 51 已中止，未产生更新。编号 52 保留原生求值方式，修正了对单精度掩码归约结果的检查。编号 61 至 69 在相同训练器下可尝试 CUDA 图复用，只用于生成里四人一批、每次一个词元的投影。提示编码、自注意力、缓存更新和抽样均留在旧入口。每批第一步重新比对 140 个投影输出，要求逐元素相同。还须核对等权技术批 52 的初始回答、四条采样、全部直接梯度、首步参数和更新后首答。若不一致则停止该方案。不同训练组使用一致的运行代码。下列后缀以实际通过的技术验收为准，正式组与对应技术批同编号。

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.desk start deskprobe_smoke51 deskprobe_fit51
python -B -X utf8 -m scripts.experiments.main24.analyze probe teacher01 deskprobe_fit51
python -B -X utf8 -m scripts.experiments.main24.trace trace01 teacher01 deskprobe_fit51
python -B -X utf8 -m scripts.experiments.main24.desk start deskequal_smoke52 deskequal_smoke61
python -B -X utf8 -m scripts.experiments.main24.desk start deskequal_fit61
~~~

编号 61 正式训练出现显存压力，早停记录及 62 号执行区别见[显存与重放](../../../outputs/pa_opsd/main24_20261221_r1/显存与重放.md)。北邮恢复时 62 号仍在等待，已撤销该队列。states.py 仅供带优化器续存文件的本机训练使用。辅助入口如下，masktrace 只验证固定旧稿的梯度。阅览页可省略最后两个参数，只看教师前向与旧组。

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.maskcheck start masktrace01
python -B -X utf8 -m scripts.experiments.main24.desk start deskequal_smoke62 deskequal_fit62
python -B -X utf8 -m scripts.experiments.main24.view viewer03
python -B -X utf8 -m scripts.experiments.main24.view_check viewer03 viewtest03
~~~

## 结果检查

每次运行的 payload 是排队前的计划，离线任务同级 bind.json 为实际硬件、代码与文件散列。result/rollouts.jsonl 保存自写 token、示范、教师提示、范围与梯度。result/steps.jsonl 保存优化与冻结检查。result/responses.jsonl 是公开读出。result/measurements.jsonl 仅记录零更新教师的条件概率。技术批不设身份外推结论。verified.json 由独立核对程序生成，只有 run.log 或进度行不能视为完成。

CE 使用原示范正文和结束词。KL 在师生共享同一段学生已写前文后比较全词表，预测第一个新词的位置为各自提示长度减一，教师不接收梯度。先在人内按有效位置归一，再按四人平均。attest.py 检查分组、相同前缀上首个分叉批的真实梯度比与命中清单。它不要求不同更新后的后续采样完全相同。

~~~powershell
python -B -X utf8 -m scripts.experiments.main24.attest traincheck01 equal_fit02 feedback_fit02 local_fit02
python -B -X utf8 -m scripts.experiments.main24.signals signals01 traincheck01
python -B -X utf8 -m scripts.experiments.main24.content cache02 equal_fit02 feedback_fit02 local_fit02
python -B -X utf8 -m scripts.experiments.main24.readout build blind01 dev archive equal_fit02 feedback_fit02 local_fit02
python -B -X utf8 -m scripts.experiments.main24.readout build fastblind01 fast fast_fit02
python -B -X utf8 -m scripts.experiments.main24.readout show blind01 1 5 full
python -B -X utf8 -m scripts.experiments.main24.readout finish blind01
python -B -X utf8 -m scripts.experiments.main24.readout finish fastblind01
python -B -X utf8 -m scripts.experiments.main24.history_scores prior02 blind01
python -B -X utf8 -m scripts.experiments.main24.review review01 blind01 fastblind01
python -B -X utf8 -m scripts.experiments.main24.view viewer04 blind01 fastblind01
python -B -X utf8 -m scripts.experiments.main24.view_check viewer04 viewtest04
~~~

[判读约定](../../../outputs/pa_opsd/main24_20261221_r1/判读约定.md)固定图题、数学错误、历史事实和教学推进的分母。每份 part*.tsv 依次记录一基清单序号、按展示顺序空格分隔的代码和理由，三列用制表符分隔。finish 要求每条出现且只出现一次。开发复核固定外部四分类，不调用裁判。对照组 Content 只用匹配的 LongTutor 原版评分，此入口不发起任何付费请求。

每份 error*.tsv 用一基序号、按展示顺序空格分隔的标记两列。数学错误标记分 A 算术、R 关系、C 条件，其余短横线，详见[补充核对](../../../outputs/pa_opsd/main24_20261221_r1/补充核对.md)。同一位学习者的相同回复只判一次，两类标注文件和混排序列都锁定后才读组别。重复阅读差异和 72 人模板检查单列。M5 另按来源关系和题号隔离，只验证提示即时作用，不使用开发首答制作经验。
