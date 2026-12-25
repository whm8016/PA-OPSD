# 已定位数学错误，保留前文后重写

[固定方案与盲读口径](PLAN.md)。入口为 `python -B -X utf8 -m scripts.experiments.tutor_rewrite20`。运行根目录为 `outputs/pa_opsd/tutor_rewrite20_20261220_r1/`。只用训练池 128 人既有初稿中的 37 个已确认数学错误，涉及 26 题。初稿、历史卡、同题评论和错误位置绑定在 `panel.py`。按原稿词元截断，保留 16 到 137 个词元，每人剩余 55 至 176 个生成位。五组共 185 份续写，触发源已知，零更新、零裁判。完整测试与部署首答是不同的问题。

## 对照和检查

* `public` 为原公开消息和原样前缀。其余组在原用户消息末附上 C 的同一备课提示，原回复前缀不变。`generic` 是通用核对，`clue` 是与之逐题等长的人工理由。未附新答案或诊断金标。已有预测诊断与策略来自原公开卡。
* `own` 仅在 7B 同稿开放审阅通过引文条件时附原建议，34/37 通过。`dk` 用原 DK 的意见，31/37 通过。二者均通过的 28/37 另列。未通过逐词回退通用。原引文可能含后文和终值，固定名单 `manifest.jsonl` 及 `panel.py` 标明。19 人至少一方的反馈直接给结果、错答案或透露部分空，五组共同保留其余 18 人做敏感性分析。i59 给出未求值算式，i90 给出与最终结果同数的上界，再去二者余 16 人。i120 两种保留小数方法单列。所有原编号从 0 起算。
* 与 [CriticOPD 第 3 节](https://arxiv.org/pdf/2610.20572#page=4) 只共享按错段生成后缀、沿新后缀比较有无反馈的两步。切点前移，提示置于用户消息，教师和学生均取 420 SFT 固定快照，未优化损失。五组逐人同批、同左填充宽度，留存段和新词不超过 192。贪心、BF16、种子 42。原样回退项 9 个、技术短批 3 个须连同每个新词的两个 logp、差值完全一致。
* `gpu.py` 只在统一调度的远端执行。以最后一个保留词预测第一个新词，递推至终止，保留所有移位后实测值。教师读该组提示和保留段，学生只读公开卡和保留段，二者沿相同新后缀。不取保留词的 logp。教师减学生，汇总时剔除终止符，空文保留失败分母。公开组每步差为零。确定性算子及同快照前后审计，不创建优化器，无梯度。
* 本机首次试验 `tests01/pytest.log` 覆盖所有原切点、逐人预算、因果移位、回退、伪回执完整复验、盲读去重和解盲统计。伪回执仅测试代码。另见 `row_stop_cpu01/` 中纯 CPU 随机小型 Qwen2 对照，真实生成库 12 行分别在预算 1 至 12 词处停下，整段回放与逐前缀重算的最大 logp 差为 2.38×10⁻⁷。真机以各次 `verified.json` 为准。

## 入口

```powershell
python -B -X utf8 -m scripts.experiments.tutor_rewrite20 prepare rewrite_smoke02 probe smoke
python -B -X utf8 -m scripts.experiments.tutor_rewrite20 verify rewrite_smoke02
python -B -X utf8 -m scripts.experiments.tutor_rewrite20 prepare rewrite01 probe full
python -B -X utf8 -m scripts.experiments.tutor_rewrite20 verify rewrite01
```

调度别名为 `w:rewrite_smoke02:probe:smoke` 和 `w:rewrite01:probe:full`，统一调度在 prepare 与 verify 之间执行 `payload/gpu.py MODEL PARENT` 并打包回传。每次使用新标签。前者 12 人是技术检查，后者 37 人包括这 12 人，须重载后复现 60 份续写和对应 logp。清单、源码、批次、原证据、回传归档、哈希保存在同一运行目录。原始加载输入与新词见 `result/rewrites.jsonl`，盲读完成前不打开。

## 遮蔽来源的单人逐稿核对

完整 verify 只输出技术回执，并写出去来源的 `blind.jsonl`。同一人相同可见后缀且同截断状态只读一遍。随机重排，遮去人号、组别、意见、概率和同文次数。对应关系单独保存在 `private/`。审阅者已看过原稿与意见，仍有从措辞猜中来源的风险。每行记录 `三位编号 判定代码 依据`，例如 `001 R1000 已改用相应底求高并让学生代入。`。代码第一位 R 为明确修正，P 为仍有原错，U 为未处理。后四位按推进、回避或不完整、新错、直答依次记 1 或 0。空文锁为 U0100。意见带答案的行逐项复查是否在**新增后缀**重新说出了同一结论。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_rewrite20.blind rewrite01 marks01 score01
```

上述命令从 `rewrite01/marks01.txt` 读取全部盲读记录，核对盲读表和生成原文摘要，在新目录锁定判例后按来源还原 185 个结果。`metrics.json` 为配对统计，`by_arm.jsonl` 为逐人逐组判读，`exposure_check.jsonl` 为需额外复核的终值和四舍五入。主表严格通过须同时解决原错、有新推进且无回避、新错、直答。每次盲读和二次复核保留原始记录，不能用新结论覆盖。

## 发送包核对

初次 rewrite_smoke01 仅在本机准备，未发送。若逐文件核对只看 prepare 阶段的清单，会误拒调度器稍后生成的 launch.sh。现在先验原始清单，再核对 launch.sh、启动命令、发出归档和每个文件的字节。rewrite_smoke02 只改变本机验收器、标签和计划摘要，GPU 程序、输入与预算逐字节相同。见 [重制核对及旧版状态](../../../outputs/pa_opsd/tutor_rewrite20_20261220_r1/tests02/repack.json)。新旧版分别保留，不能替换已经归档的旧材料。

解盲后另查终值和 i120。把每行写为 `原编号 条件 盲读键 判别 理由`，判别可用 `same`、`other`、`related`、`none`、`rounding`，分别指终值一致、给不同终值、同数或关系而未报结果、没有复述和四舍五入专项。保存为 `rewrite01/exposure01.txt`，再运行 `python -B -X utf8 -m scripts.experiments.tutor_rewrite20.report rewrite01 score01 exposure01 report01`。主表和各敏感性分析均不改原始盲读判定。

同稿评论本身的复判可独立运行 `python -B -X utf8 -m scripts.experiments.tutor_rewrite20.matched_review 新标签`，标签只用小写字母、数字、下划线。只读原始 C 的验收和旧稿意见，单独写入同层新目录。首次输出为 `outputs/pa_opsd/tutor_feedback20_20261220_r1/matched_notes01/`。
