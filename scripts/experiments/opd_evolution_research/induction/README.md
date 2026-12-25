# 历史证据、固定教师回放与经验提炼

2026-12-19。入口均从 D:/OPSD 执行，各阶段使用新目录。项目输出前缀为 outputs/pa_opsd/adaptive_tutor/。不修改先前训练入口、模型或原始数据。

- [第一次 SFT 与短蒸馏审计](../../../../outputs/pa_opsd/adaptive_tutor/bias_1219_02/训练审阅.md)
- [教师回放及两个独立短批](../../../../outputs/pa_opsd/adaptive_tutor/repair_1219_02/结果.md)
- [407 条来源与候选](../../../../outputs/pa_opsd/adaptive_tutor/mine_1219_02/经验提炼结果.md)

## 离线操作

```powershell
$pkg='scripts.experiments.opd_evolution_research.induction'
python -B -X utf8 -m "$pkg.audit" audit_new
python -B -X utf8 -m "$pkg.repair" prepared_new
python -B -X utf8 -m "$pkg.pool" pool_new
python -B -X utf8 -m pytest tests/test_induction_1219.py -q -p no:cacheprovider
```

audit 核对 12 月 15 日三套训练包、420 条训练监督和 140 名开发学生的旧部署结果。历史和词频规则仅作诊断，原始文字始终保留。repair 在训练池构建逐例掩码和四种教师视图，控制量在[对照约定](../../../../outputs/pa_opsd/adaptive_tutor/repair_1219_02/对照约定.md)。pool 只合并原始分组许可的公开输入和历史采样。相同文本输入可对应多人，有 ID 时核对 ID，无 ID 时不接受歧义。保留源文件、行号、原词元与停止标志的关联。

## 真机操作与授权范围

当次 SSH 地址和空闲 GPU UUID 由当前实例确定。remote 仅允许零更新前向和真实短批，用既有 Bridge、ship 和 CREATE_NO_WINDOW。先运行四条 pilot，再做 forward，核对前四条完全一致。both 是基座上屏蔽部分标注的短批，optional 是固定 SFT 教师下按证据选用历史的短批。每组一步，训练不保留部署权重。

```powershell
python -B -X utf8 -m "$pkg.remote" launch prepared_new $server $port $uuid pilot forward both optional
# 后台完成且核对各阶段 verified.json 后执行
python -B -X utf8 -m "$pkg.analyze" prepared_new
python -B -X utf8 -m "$pkg.analyze" prepared_new both optional
python -B -X utf8 -m "$pkg.idle" prepared_new
```

collect、synthesis、refine 仅用于本轮有授权的归因、归纳和反例检查。86 批归因、九次分组归纳和七次初审，另三次定向归纳和五次复核。授权已经用完，不能重发。每个调用目录保留 claim、回执、词元用量及解析正文。followup.json 为本轮最终判断。旧版风险文字判断保留在 source_snapshot，现版初审改读布尔风险，未重新发送初审。gate 只核对跨题材料和等长提示，不生成、不计分。其结果经过编辑，对全体适用的条件要按已锁定 panel 强制打包。尚未进行跨题评测、正式消融、慢循环对照或模型继承。后续需重新按阶段授权，禁止复用该次预算。
