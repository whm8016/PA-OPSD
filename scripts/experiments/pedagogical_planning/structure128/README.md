# 第二路，Qwen 的数学关系、证据和诊断

输出根目录为 `outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1`。以下为本轮记录的模块调用。每次运行写新目录，既有编号和裁判授权不可重放。Windows 远端入口经无窗口进程启动，沿用 qwen_md.job 的双锁、SSH/SCP 和哈希回传。北邮用户管理实例。

```powershell
$env:PYTHONHASHSEED='0'
$m='scripts.experiments.pedagogical_planning.structure128'
python -B -X utf8 -m "$m.build" data02
python -B -X utf8 -m "$m.alignment" align02
python -B -X utf8 -m "$m.score" base01 base
python -B -X utf8 -m "$m.run" short02 short
python -B -X utf8 -m "$m.review" audit01 short02
python -B -X utf8 -m "$m.run" math01 math
python -B -X utf8 -m "$m.review" math_read01 math01
python -B -X utf8 -m "$m.deploy" smoke01 short02 2
python -B -X utf8 -m "$m.score" smoke_read01 smoke01
python -B -X utf8 -m "$m.run" balanced01 balanced
python -B -X utf8 -m "$m.review" balanced_read01 balanced01
python -B -X utf8 -m "$m.select" selection02
python -B -X utf8 -m "$m.run" short03 resume_short math01
python -B -X utf8 -m "$m.review" audit02 short03
python -B -X utf8 -m "$m.run" learn01 deploy math01
python -B -X utf8 -m "$m.review" learn_read01 learn01
python -B -X utf8 -m "$m.deploy" official01 learn01 140
python -B -X utf8 -m "$m.replay" replay01 official01
python -B -X utf8 -m "$m.score" read01 official01
python -B -X utf8 -m "$m.judge" plan01 plan
```

其中 run 和 deploy 可追加 local 仅封包。正式评分入口 judge 的 judge01 send 限本次一个最终模型，最多 700 次，无重试，已完成 460 次，不能再次调用。基座复用北邮 deepseek-v4-flash 缓存。短批不送评。评分后执行 compare、verify_grade、view，分别传入新目录名。coverage、support、failures 分别核对旧状态表、新关系表及 14 人失败情况。结果见[正式报告](../../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/结果与审阅.md)。

早期 data01 的官方策略名排列未固定。data02 按旧基线哈希种子重建。训练入口同时校验两个版本的数学、状态、分组和标签文件一致。正式训练只取 data02 的原提示。数学起点预测复用 math01 的 step0。selection01 尝试读取未重复生成的起点稿而停止，selection02 改查同基座、同初始参数、同训练设置与同输入。均衡版只换关系行，未通过预设选择条件。

## 固定的比较

- 以 LongTutor ba40af3b 的干净归档为准，用 Git 原始字节复查四个脚本。Qwen2.5-7B-Instruct，提交 a09a354。先与同批开发集原版基座配对，论文表 2 另列。开发集已反复使用，未动封存集。
- 沿 qwen_md 的题簇分折，从 420 人扣除折 0 的 95 人后按种子 42 洗牌取 128 人。旧 public128 跨两个池，未复用。当前题号与开发集不交，题簇有一簇重叠。未将 199 条原历史中出现的题目全局剔除。
- 数学监督来自 structure420 的 01_当前题.csv 及 transfer420 的 build03/teacher_only。只取可见文字、已审核的同构、变式、局部步骤。暂停、未核准不充当负例。旧题选择沿同一人的严格在先候选，选数学更接近者并复原该次正误。两种排列同人计一次。覆盖少且须已有不同等级候选，不能外推到开放检索。
- 数学阶段 125 条两遍，补两条选择凑满 252 条。种子 42，NF4 基座、r8、alpha16、注意力 q/k/v/o，AdamW 1e-4，每 4 条一步。控制相同输入比较训练前后完整标签加换行的对数概率和自由生成首行。自由生成上限 96，未结束计失败。fresh 只对数学辅助训练题号去重。
- 继承数学参数，重置优化器，学习率 6e-5。先给同批 128 人严格在先的候选和 handoff03 统计，直接监督英文诊断。再以官方 199 条历史和三道原问题监督同批 128 人完整 JSON。训练只读目标词元，输入为提示加目标去末词，末 N 个 logits 预测 N 个目标。各字段内按词元平均再加权。三问各 0.115、诊断 0.39、理由 0.09、策略 0.035、正文 0.09，余量用于格式含结束符。官方诊断训练使用金标记忆前缀，部署读取模型自产前缀。仅凭对基座的变化不能分离多项监督的因果贡献。
- 部署使用 BF16 vLLM 和原版 eval_ai_tutor.py，温度 0，最多 3000，原校验、重试、空回复。只接入预测和留存原文。部署不追加数学关系、统计卡或诊断预测。官方 Evidence 是 IE、MR、HC 三类问答。score 独立报告诊断单项离线复核与精确匹配，正式评分由 compute_ai_tutor_eval_metrics.py 完成。官方 Macro-F1 用金标与预测并集，空类保留。固定四类另列。准确率可受裁判影响。
- 本轮为监督训练。后续固定教师在学生同一真实前缀读取额外数学审核和严格时序状态，先检验教师对独立目标的纠正和破坏，再经 action_distillation/v3.py 或 cycles.py 进入 OPSD。自进化只从训练侧轨迹提经验，按来源学生和题簇隔离验证，和相同父代继续训练、等长中性提醒比较，部署撤去经验。两项均不计入本轮成绩。
