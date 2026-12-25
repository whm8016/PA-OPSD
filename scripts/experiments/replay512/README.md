# LongTutor 导师正文上限对照

本次[运行目录](../../../outputs/pa_opsd/replay512_20261221_r1/)复用五组 Qwen2.5-7B-Instruct NF4 和 LoRA，训练 0 人、更新 0 步。正式前向与开发集评测均为固定 140 人，每组一份，封存集未使用。保持原组相同的提示词元、预测诊断、顺序、左填充、BF16、贪心解码和 batch。M1、M2、M2u 每批 4 人，完整示范 CE 和首错纠正 CE 每批 12 人。仅将部署正文上限从 192 提到 512，训练采样配置、LongTutor 完整 JSON 默认 3000 及官方评分 2500 不变。

## 入口与归档

在仓库根目录执行。以下是这次实验的复现记录。新实验须另建目录，先核查实例、配置及历史账本。原始归档及固定提交保持不变。历史训练包里的 code.zip 仍冻结在旧版，不能用旧包的默认值做 512 评测。run.py 只替换本次归档里三处生成入口代码，保存重打包内容和校验值。复用旧权重时走本目录的零更新入口。

```powershell
$env:PYTHONHASHSEED = '0'
$m = 'scripts.experiments.replay512'
python -B -X utf8 -m unittest discover -s tests -p test_replay512.py -v
python -B -X utf8 -m "$m.history" history01
python -B -X utf8 -m "$m.start" run short02 full02
python -B -X utf8 -m "$m.start" score full02
python -B -X utf8 -m "$m.audit" audit02
python -B -X utf8 -m "$m.report" report01
python -B -X utf8 -m "$m.summary" report01
```

- history.py 搜索同名单 140 人的词元记录，按文件哈希去重。仅根据词元列出未见停止标记的记录。若原脚本未保存结束标记，不能直接解释为截断。
- plan.json 绑定原始记录、适配器及批大小。start.py 隐藏运行。run.py 使用项目原有设备锁与静默传输，复核基座和权重。gpu.py 仅输入已归档的部署提示，保存原始回复、结束标记、耗时和零更新证据。首轮 short01 将两组 12 人批按 4 人执行，触发前缀不一致拦截，未进入评分。short02 恢复原批大小。技术批与正式组分开存档。
- stage.py 等每组 140 条生成完再校验，逐题核对前 192 个词元或更早的自然结束。score.py 只评变化或调用失败的项目。原四维调用固定提交的官方函数。IC 沿用原提示和 1 至 5 分规则，有效的无内容或证据不足判定不因分数为空而重试。原 IC 已完成的不同输出预算沿用历史回执，本轮 IC 的裁判上限为 12288，截断不采信。
- 全任务累计上限 1500 次，原有 983 次。北邮 deepseek-v4-flash，温度 0。单进程锁定，调用前写入 claim，IC 和官方分数共用剩余预算。按题号聚类配对，固定种子 42，重抽 20000 次。原文和所有缺分均保留，以有效配对数解释分差，单独报告改写部分。不能从长度变化反推训练监督变化。

本次正式回传为 full02。audit.py 复核部署历史、训练池和样本划分。完整示范组的首个 official 目录连续出现 14 次 502，停止后在 official02 恢复，先试一份再按五份一批核对。原请求全部计入总账。retry.py 仅用于同一任务缺分复查，轮次 3 按组保存，轮次 4、5 合并未完成的 IC 请求到 grades/pending，已完成的无内容和证据不足不再请求。以上评分入口与本次归档绑定，不能重置额度。report.py 和 summary.py 可在相同输入下另指定新输出目录离线复算，生成 stats.json、scores.jsonl、missing.jsonl、逐题对照.html 和结果.md。
