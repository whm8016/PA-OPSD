# SFT420 · teaching-v4

此目录是 Qwen2.5-7B-Instruct 的 LoRA 适配器和配套学情卡模型。需使用本项目教学代码与 Qwen2.5-7B-Instruct 基座 a09a35458c702b33eeacc393d103063234e8bc28。无需旧 SFT420 或 OPSD 权重。原始训练为单轮 420 人，批量 4，学习率 5e-5，105 步，种子 42。学生回复正文及结束符做交叉熵监督，首答贪心解码，每批 1 人，最多生成 192 词元。

## 本地使用

从 D:/OPSD 根目录运行，使用可信的原始发布目录。输入格式参见 example.jsonl，其中有一条脱去学生标识的开发样例，仅供本地验证。上游应保证 history_info 是当前作答之前的有序前缀。相同时间的作答以原始顺序为准。对任意未排序、时间无序或夹带未来记录的输入，不能直接按此协议推理。

```powershell
$p='outputs/pa_opsd/teaching_v4_sft420_20261223_r1/release01/SFT420-teaching-v4'
$run=Join-Path (Split-Path $p -Parent) ('infer_'+(Get-Date -Format yyyyMMdd_HHmmss_fff))
New-Item -ItemType Directory $run | Out-Null
python -B -X utf8 -m scripts.experiments.history_retrieval420.teaching --bundle "$p/bundle" --input "$p/example.jsonl" --output "$run/request.jsonl"
```

上面的命令只构卡。已备齐项目推理环境与基座的机器，可以在同一入口传入 --base 基座目录 --adapter 适配器目录 --device cuda，输出指定到新的文件。也可在本机用 Harness 只构造 public，将两条消息交给部署端。评分前调用 Harness.check 核对协议、实际消息和原始回复。检查器可能漏检或误报，不替代官方 Content 评分。

本包不含基座和完整代码环境。checksums.json 可用于本地 SHA-256 核对，adapter/harness.json 记录了协议指纹。请勿把旧适配器改标签当作新模型使用。
