# LongTutor 同一初稿上的完整列式复核

2026-12-18 分工更正时暂停。仅完成教师前向和 8 题真实短批，[完整记录](../../../../outputs/pa_opsd/opd_evolution_research/equation_review_20261218_r1/首轮教师与短批审阅.md)。first42_01 在本机排队时取消，未上传或正式训练。下列正式命令只供说明，复用时须更换阶段名。后续筛选和读出程序未进行真机验收，不得作为已完成结果。

本分支以受控数学任务检验教师纠错与破坏，使用模型新写的草稿。另一路 20261218_r1 保留历史轨迹上的自然语言检验，两项不得合并。新文件全在 equation_review 下，结果和逐题副本见 [输出](../../../../outputs/pa_opsd/opd_evolution_research/equation_review_20261218_r1/) 与 [研究约定](../../../../outputs/pa_opsd/opd_evolution_research/equation_review_20261218_r1/研究约定.md)。大文件所在目录联接到 Windows 用户目录的 LOCALAPPDATA/OPSD。项目使用 Python 3.14、本机 tokenizers、NumPy、PyTorch 和 pytest，保留 .codex_tmp/diagnosis_probe_deps 及原始离线数据目录。依赖 LongTutor ba40af3、step_state 的 inventory01、replica01 和 algebra02。每项都核对上游哈希，保留失败回执。

在 D:/OPSD 下用 python -B -X utf8 -m scripts.experiments.opd_evolution_research.equation_review 加以下参数。不覆盖现有目录，复核用新阶段名。每阶段保存输入摘要、源文件、样本、日志、状态与校验。GPU 命令只在当前实例获授权且排队空闲时使用。上游一元方程给出参照解，roles.tsv 由 Codex 另按题面写明 x 的含义与可供核算的一种列式。没有第二位独立标注者。公开端获得变量定义。这是题库内的受控辅助，未验证对任意新题自动设未知数的能力。

| 阶段 | 调用参数 | 输出 |
|---|---|---|
| 整式交叉检查 | verify_roles roles02 | 230 道题与未知量，保留初次抄录失败 roles01 |
| 题簇、学生划分 | panel panel01 roles02 | 213 个训练情境，23 个验证情境，83 个外部情境 |
| 提示与时间审计 | prepare inputs02 roles02 panel01 和 controls source_check01 inputs02 | 等长比较、严格过去初答和公开字段，首版长度失败 inputs01 |
| CPU 测试 | tests tests01 | 词元掩码、数学解析、输入与分母 |
| 接入核查 | access access01 | SSH、SCP 无窗口回环与基座环境，零更新 |
| 零更新试跑 | ship smoke01 access01 inputs02 smoke 和 check smoke_check01 smoke01 | 四题两种草稿的复核，准确性另报 |
| 教师资格 | ship probe01 access01 inputs02 probe smoke_check01 和 check probe_check01 probe01 smoke_check01 | 从实际前缀生成整式，另存参考串逐词概率；仅训练池 |
| 配对统计 | stats probe_score01 probe_check01 | 先按题、再按簇等权，保留失败、分层、净变化和区间 |
| 独立代回和疑例 | independent probe_audit01 probe_check01 probe_score01 与 sensitivity aspects01 probe_check01 | 验算和分组置换，补查等根、等比例和合法比值 |
| 固定诊断 | diagnosis diagnosis01 | 只复用原联合 42 的诊断与 ID，无新评分 |
| 同题换未知量 | roles_shift roles_shift01 inputs02 | 人工另设 61 个未知量，74 份错题，只作外部核查 |
| 训练预检 | tests tests03 和 pretrain pretrain03 | 梯度公式、时间与题目信息、入口加载及三种子排列 |
| 真实短批 | training update_smoke04 access01 update_smoke 42 | 每组两步，CE 与 KL 各自验梯度，固定输入形状改变后文及已见词 |
| 短批验收 | update_check update_check02 update_smoke04 和 short_audit short_audit01 update_smoke02 update_check02 | 检查损失、实际更新、回放和 21 处因果干预 |
| 去重核验 | repeated repeated01 probe_check01 | 固定同题相同初稿，只留第一次和只留末次分开复核 |
| 正式训练与验收 | training first42_01 access01 first 42 update_check02 和 update_check first42_check01 first42_01 update_check02 | 种子依次为 42、314、2026，每个种子单独建目录 |

所有分组沿用相同的系统要求。P 只有公开消息，N 加通用要求，W 加验算数值，M 加数学分解。N、W、M 同题等 token，◇ 用于补齐。所有组保留相同的草稿原始编号。监督目标为复核整式，F1、Content、记忆语义及学习效果均未在此任务中产生。程序识别的是第一行一元一次等式与核过的解是否相容，允许等价表示，不保证语言解释和教学时机正确。无外部裁判。

## 实际训练入口

使用 [V3](../../action_distillation/v3.py) 的 equation-review 分支。Windows 上的 training.py 上传核过的 V3 文件及其依赖，远端以 v3.py equation-review 和基座路径调用 train_equation.main。外部脚本有变动时沿用短批的 V3 代码快照。固定教师是禁用所有 LoRA 的 Qwen2.5-7B。基座 BF16，学生可训练部分 FP32。旧版 policy_gpu.py 只复用初始化、张量和写日志的方法，初始日志会打印其旧的三个词表子集。实际训练程序没有调用旧的三位决策，result/config.json 记录全部 152064 个输出位置和 151645 终止符。

初稿固定为 probe01 的真实公开采样。CE 在完整示范复核式上训练，KL 在实际采样的复核式每个前缀上训练，教师和学生看到的草稿、复核请求和已生成部分以原始 token 核对。第一处监督使用最后一个提示词位置。损失先在每条生成内对未填充位置求平均，再按批内人数平均。二项分别反向，累加后裁剪和更新。每个组重新加载同一 LoRA 起点，使用新优化器。输出含 prompts、步记录、保存并复载的权重、冻结基座指针及前后分布检查。具体对照见[训练约定](../../../../outputs/pa_opsd/opd_evolution_research/equation_review_20261218_r1/训练约定.md)、[筛选条件](../../../../outputs/pa_opsd/opd_evolution_research/equation_review_20261218_r1/经验筛选口径.md)与[外部读出](../../../../outputs/pa_opsd/opd_evolution_research/equation_review_20261218_r1/外部读出约定.md)。
