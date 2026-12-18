# 同题配对的直接讲题监督

[训练约定](../../../../outputs/pa_opsd/evidence_gate_20261216_r1/预案.md) · [短批和梯度审阅](../../../../outputs/pa_opsd/evidence_gate_20261216_r1/短批审阅.md) · [首引和撤卡结果](../../../../outputs/pa_opsd/evidence_gate_20261216_r1/短回答结果.md)

2026-12-16 至 17。Qwen2.5-7B-Instruct NF4，复用联合 42 的 LoRA。plain 和 paired 每人四次监督，前两次学习基于公开答对记录的引证，后两次均学习同一句直接看题的开头。唯一干预是后两次有无记录和对应摘要。使用 time_binding 已核验的 42 名训练学生和固定 140 名开发学生，复用 citation_value 的题号面板。配对的两个时间版本撤卡后相同。训练不读参考教学正文、诊断金标或裁判分，没有教师损失，未开启封存集。正式评分另走已授权的独立入口。开头只有前三个词元掩码，部署从空回答生成。

## 运行方式

从 D:/OPSD 根目录执行 `python -X utf8 -m scripts.experiments.study_cards.evidence_gate.<模块> <参数>`。以下是本次原始阶段名。每个模块新建独立目录，已归档的同名输入由哈希核对。新实验更换 BASE 和相应传输入口的目标根，保留旧结果。需要项目原有分词器以及已存档的输入、基座、LoRA 和冻结评测程序，路径见 panel.py、ship.py。

| 入口与参数 | 用途 |
|---|---|
| panel panel01 | 固定监督词元，逐条对齐，生成改号、空卡、原卡清单 |
| audit audit_smoke01 smoke01 | 先真更新各 1 步，在本机重算 LoRA 位移、直接梯度、长度和开头 |
| diagnose diagnose_smoke01 smoke01 | 诊断单项离线复核。按四分类全分母输出矩阵 |
| audit audit_fit01 fit01 | 正式各 11 步，复查与短批首步一致性和 16 对同输入生成 |
| diagnose diagnose_fit01 fit01 | 核对两个写作组的真实诊断读出完全相同 |
| compare compare01 fit01 audit_fit01 | 配对前 16 词元，按原题和学生各重抽 2 万次 |
| independent independent01 compare01 | 重新读四组原始生成，从文本解析并逐人核对，排除单题支配 |
| strata strata01 | 按 sample ID 与 Harness 旧输出关联，诊断同错和提示风险 |
| view short_view01 | 生成无网络请求的逐人浏览页 |
| precheck precheck01 | 预先按题抽样，在旧组数据上检查新指标 |
| full_panel full_panel01 | 取两组已保存权重，生成原卡和 32 题成对输入 |
| full_audit audit_full01 full03 | 全文原卡 140 人及同批 32 题压力试验分记 |
| blind blind01 audit_full01 | 撤卡全文隐去组名并按同人同文合并，逐份核对 |
| snapshot hidden snapshot01 | 只读回传 full03 中原卡已生成的文件，和最终整包逐个核对 |
| diagnose diagnose_full01 full03 | 诊断单项离线复核，四分类矩阵和全部分母 |
| delay delay01 audit_full01 | 按完整输出重新定位首次引证，检查真实空卡 |
| labels labels01 | 核对匿名原稿和事先写入的标签后，恢复每人四组撤卡来源 |
| math_review math_review01 | 只对抽中 20 道纯文字题的三组原卡全文去重并打乱 |
| math_labels math_labels01 | 保存 59 稿判断后对照真实来源，报告数学问题 |
| free_read math_inputs02 pack full03 snapshot01 | 仅取 86 份不含图的题，与原冻结数学读出对齐 |
| readout math01 math_inputs02 | 隐藏进程，CPU 离线读出，需禁用 CUDA、HF 初始化联网和多余缓存 |
| free_read math_stats01 math_inputs02 math01 | 逐项检查旧模型签名和同文后比较，不等价于官方评分 |
| freeze_eval model_queue01 full03 audit_full01 | 只读已核对的旧分，准备未发送的同文去重队列 |
| factor factor_panel01 | 仅用预测为步骤错误或回忆失败的 102 人，同题四种诊断与策略 |
| factor factor_stats01 factor01 | 只核对独立探针，按题聚类复算两项差及交互 |
| equal_length equal01 | 核对 102 个同词元长度对照和抽查题重合范围 |
| view view01 audit_full01 factor_stats01 | 合并短开头、全文与提示干预明细 |

评分先使用 `grade --check` 核对官方格式、哈希和 273 个唯一任务，再以 `hidden --window` 检验无控制台。正式入口 `hidden --content-273-no-retry` 只用于这次已授权的 model_queue01，不能沿用额度或重发失败。北邮 https://myai.bupt.edu.cn/llm-gw/v1 的 deepseek-v4-flash，官方提交 ba40af3b9e976f5960c42a15a645c0e9c3a7d718，保留原回复和裁判返回。仅始终有卡、同题配对两组原卡全文各 140 份，同人同文 7 份仅发一次。未评固定位置组。

| 纯本地复核入口与参数 | 输出 |
|---|---|
| evaluate model_stats01 | 配对四维均分、独立综合分、失败上下界和用量 |
| recheck_scores model_stats01 | 将逐份原始返回送回原版解析器，模拟客户端，新增请求为零 |
| sensitivity sensitivity01 model_stats01 | 缺失边界、逐题剔除、预测分层和数学案例 |
| scored view02 view01 model_stats01 sensitivity01 | 原文与逐稿评分，按哈希绑定复核标签和已有对照 |
| history_cost history_cost01 | 用正式原文分组，分解相对联合 42 的历史分差，事后描述 |

监控及训练、生成、CPU 读出在 Windows 以隐藏窗口启动并分别重定向 stdout 和 stderr。接入先按[接入指南](../../../../docs/北邮普惠算力平台接入指南.md)核实实例和端口。本次实际 21592，不能据此假定以后端口相同。用 tutor_inherit.access hidden 写入 access01。传输命令示例为 `python -X utf8 -u -m scripts.experiments.study_cards.evidence_gate.ship hidden outputs/pa_opsd/evidence_gate_20261216_r1/check01 check`。依次为 check01 check、smoke01 start、短批独立审阅、check02 与 check04 check、fit01 start、审阅及打包、check03 check、full03 start、check05 check 和 factor01 start。独立子进程与 SSH、SCP 均无控制台。start 在显卡空闲时启动，记录 PID，轮询和回传。watch 接回同一 PID，status 只读，confirm 仅核对失联且本机没有启动回执的阶段。部署包、启动配置、完整日志、返回码和本地回传哈希保存在阶段目录中。之前的 full01、full02 经核对均未启动。回传核验后通过 handover hidden 和 notify 模式核查作业及队列。平台停止和释放归用户操作。

full03 的生成入口 complete.py 对原卡先做 4 人短批，随后 140 人，批量 4。压力试验每组先 4 对再 32 对，每批 8 对，两个批量产生的相同提示可能有差异，短批不计入总体。每份贪心上限 192 词元。factor01 的 intervene.py 只生成 16 词元，4 人试后 102 人，每批 2 人，每人四种输入放在同一前向。只改提示末尾，归档的 prediction 仍然是分类器原标签。交叉条件不当作正式输入。两项均为零更新。

[全文结果](../../../../outputs/pa_opsd/evidence_gate_20261216_r1/全文结果.md) · [数学抽查口径](../../../../outputs/pa_opsd/evidence_gate_20261216_r1/原卡数学复核.md) · [配对分析](../../../../outputs/pa_opsd/evidence_gate_20261216_r1/配对分析.md)

本地测试 `python -m unittest discover -s tests -p test_evidence_gate_1216.py` 和 `python -m unittest discover -s tests -p test_gate_stats_1217.py`。页面检查 `node tests/check_gate_view.js <离线页面文件> short` 或 `long`。CPU 数学读出使用 CUDA_VISIBLE_DEVICES=-1、HF_HUB_OFFLINE=1、ONEDNN_PRIMITIVE_CACHE_CAPACITY=16、DNNL_PRIMITIVE_CACHE_CAPACITY=16、TOKENIZERS_PARALLELISM=false。
