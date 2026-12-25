# 本地比较 17 组正式学生和同一 420 SFT 父代

在仓库根目录执行，输出到 [tutor_weights20 目录](../../../outputs/pa_opsd/tutor_weights20_20261220_r1/)。已完成 [audit01](../../../outputs/pa_opsd/tutor_weights20_20261220_r1/复核结果.md)，复跑另起新名。读取主链锁定的 18 组，去掉起点 sft，对各组实际回传文件计算一次学生与父代间差值。测试会复验已锁的 audit01。

```powershell
python -B -u -X utf8 -m scripts.experiments.tutor_weights20 audit02
python -B -X utf8 -m unittest scripts.experiments.tutor_weights20.test_weights -v
```

输入为固定 128 人训练清单与开发 140 人，匹配返回清单、包内哈希、训练端记录和各组 adapter_model.safetensors。逐投影结果在每组 JSONL，汇总及来源见 summary.jsonl，输入和输出摘要见 complete.json。本机使用 NumPy 和 safetensors，训练、GPU 和裁判调用均为零。结果只用于验证权重更新，无法代替部署首答评价。
