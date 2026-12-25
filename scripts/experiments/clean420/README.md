# 固定工作流 · SFT420-Clean-v1

适用于第一轮 LongTutor 420 名学生的教学回复。按[七步规范与八项规则](../../../docs/LongTutor_SFT420_清洗与验收_v1.md)执行，见[本轮结果与例外](../../../outputs/pa_opsd/clean420_20261222_r1/report.md)。脚本固定到当前语料和证据，能离线重建与验证。解题、修订和裁决仍需语义审阅。不能将执行命令等同于重新独立判断。

## 进入训练前如何取数

在 D:/OPSD 根目录使用普通 Python，禁止 -O 或 PYTHONOPTIMIZE。依赖项目现有 Python 环境、原始数据包、上游导出、Qwen 分词器及本轮复核档案。验证正式文件用以下代码，无需开机或联网。

```python
from scripts.experiments.clean420.freeze import load_clean
rows = load_clean(
    "outputs/pa_opsd/clean420_20261222_r1/final02",
    "d97e0b355f680d0711e4e94478d2a3e16573496cb65659831309971881f5ad79",
)
```

只允许 public 进入学生提示，正文取 content。id 和 prediction 沿用原协议。严禁把 questions、trace、review、changes 或示范解析拼进学生输入。读入器检查发布文件外部固定摘要、清单所列附件、原文件、行序、逐条正文和其余字段。旧训练入口仍校验旧清单。接新版本时显式指定版本和摘要，保留旧入口的保护。训练前仍需核验 CE 位移与掩码、实际更新、冻结教师、部署首答和评测协议。

## 七步执行

1. 固定原件及划分。见 __init__.py 的 SRC、PIN、PANEL、AUD 和 verify.py 的数据路径。按 id 对齐原始金标、实际训练包、历史、首次送训记录，核对 140 人开发集与 128 人子集。检查训练和开发的学生、题目、题干、历史摘要交集。输入范围一旦改变，应另建数据版本。
2. 为每个不同题目先列所有子问，解题、验算，再查解析和原图。math_?.jsonl 每题保存 qid、slots、proof、guide、avoid、limit。图示无法确认时只给可核实的读图方法。若缺失信息令教学下一步也无法成立，保留待决。图像只供复核。
3. 核对证据。按完整时间戳检查每个卡内事件能否回查原记录且严格更早。无卡、同秒、重复不明均不能推断经历。links.jsonl 先独立记录行号 i、usable、best、relation。可用性和实际采用情况不同须写裁决。baseline_a 至 c 存原稿独立回看，行号从 1 开始，各 140 条。seen 为全组，no_step、no_history、useful 为相应子集。
4. 依据 R1–R8 标记原文，保留原始风险记录。历史事实、数学、每个子问、教学动作、表达逐项核。预测诊断只用于选择提示，不能当作学生错因。评审须检查无编号的猜测和疑问句预设。
5. 编辑者优先保留有依据的关系和步骤。edit_a 至 d 每人一行，格式为 行号|逗号分隔的可见旧题编号或减号|理由|完整正文。后续用两位递增编号 patch_01.txt 等追加替换，禁止覆盖。若仅为话术、篇幅或去编号而改，也计入改动并报告。题号留在证据文件。
6. 换上下文交叉阅读。cross_?.jsonl 含 i、正文 SHA-256、verdict 和 reason。盲审按 blind.py 的 PROMPT 只给 public 和待审全文。回执绑定请求摘要，必须有全部小问、历史、数学、下一步和问题清单。额外独立复读使用成对的 extra_blindNN 和 extra_reviewNN 文件，核对公开输入和正文摘要。建议退修的稿件更新后重审。仍有异议时 decision_NN.jsonl 按 i、hash、why 写裁决，保留原始意见。核对原图、题面或算式后才能反驳评审。无证据不能豁免。
7. 重新核对全部 420 条与当前最终稿精确匹配。实际调用 study_cards.plan_a.train.tokens_for，逐人比较历史 prompt 词元，回读正文、聊天模板、终止符和长度。检查全部争议和失败。仅在目录有 release.json 且摘要一致时才可使用。trace.jsonl 提供按句字符位置和整条 R1–R8 证据索引，具体复核意见见 review.jsonl。上线后发现错误另发版本，登记受影响的权重。

## 离线复现

从仓库根目录执行。每次运行选择未使用的目录名，在实验留痕登记。以下命令不调用模型服务，freeze 内会再次执行 verify。现有 tests 固定核验 final02。

```powershell
python -B -X utf8 -m pytest tests/test_clean420.py -q -p no:cacheprovider
python -B -X utf8 -m scripts.experiments.clean420.verify check02
python -B -X utf8 -m scripts.experiments.clean420.freeze reproduce01
```

首个参数仅为本轮目录下新子目录的名称。比较 sft420_clean_v1.jsonl 的 SHA-256，绝不从 candidate 自动回填。上述路径用于重建同一批次。另批次须设独立工作目录 R、更换原件与清单固定值、核对题库和规模，重建每个步骤的证据和回执。不能继承本轮审核结论。

## 联网复核的运行约定

本轮已结束，不用再调用。未来需新增复核时，先检查同任务总预算和北邮授权，在新目录准备上述文件。Windows 普通 Python 运行 python -B -X utf8 -m scripts.experiments.clean420.blind 会隐藏启动一个工作进程，保存 runs 下的 launch、config、日志及逐请求 claim、response 或 error。每次一个学生，模型与提示见 blind.py。通过独占锁限制单工作进程，14 路并发，SDK 重试关闭，每份请求摘要最多 3 次，目录上限 950，另受同任务合计 1000 次授权限制。不能拆目录绕过总额度。

编辑全部完成后在 R 放置空文件 finish，队列排空后退出。stop 表示停止派发并等待已发请求。核对 exit、日志、全部请求和最终稿覆盖率。进程中断的请求按已占用额度登记。replay 模块仅可对已存的完整响应重新解析，不能把 length、中断或空字段计作审过。盲审失败、审稿缺失、分歧无依据时应阻止发布，若改用同源独立上下文替代，须明确标出覆盖方式。本轮 420 条均有异模型盲审。
