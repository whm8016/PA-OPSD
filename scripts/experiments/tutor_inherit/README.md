# LongTutor 7B 单步训练和审阅

[短批结果](../../../outputs/pa_opsd/tutor_inherit_20261216_r1/结果.md) · [训练约定](../../../outputs/pa_opsd/tutor_inherit_20261216_r1/短批约定.md) · [核验结果](../../../outputs/pa_opsd/tutor_inherit_20261216_r1/verify01/verified.json)

## 执行链

本阶段由 Codex 自审。原料为 lesson_rank_20261216_r1/pack01 的公开输入、grounded_opd_bupt_20261215_r1/uniform 的联合 42 与原 prompt token。pack.py 逐一核对固定 420/140 中的学生和当前题拆分、抽取题干不交叉、历史在先和分词。训练序号 1、2、15、20、50，开发序号 23、25、41、52、57、85、105、132，只为短批预先选的无图题。高频旧题号可在别的学生的历史出现。没有传入参考答案或开发标签。

access.py 核验实例以及联合 42 权重 SHA256。ship.py 复用 tutor_repair/runner.py 的加载、冻结审计、原始生成部分，并按此阶段修正元数据。每阶段保留生成的 engine.py 和 packet.tgz。capture.py 先做零更新自由生成。review.py 只读训练输出和公开历史，校验修正与保护段边界。首轮 update01 报错保留，第 2 人正文重新编码后第 118 位 token 不一致，第 20 人结尾与换行同一 token。修复后直接截取原始 token 并验证解码，使用 update02。第一次 SSH 轮询中断，按同一 launch.json 继续收取，无重复启动。

step.py 使用原工程的 Qwen2.5-7B-Instruct a09a354 基座，4 bit 加载、BF16 运算、FP32 LoRA，种子 1216，dropout 为零。默认适配器训练，snapshot 为独立只读参数。每次输入为公开提示加目标序列去掉最后一词。取最后 T 个 logits 对齐 T 个标签，独立走完整序列和左移核对。目标为两位学生各自修正段 CE 均值再等权。前三个共同词元没有直接梯度，修正段中仍有沿用原文的字。无独立诊断、动作、格式或教师 KL 项。保护段不直接加进目标，分别计算四条梯度，按小规模二次规划将一步 AdamW 位移投影到四个半空间。仅适用于当前单步，未实现跨轮优化器状态传播。

一次真实步，学习率 2e−6，权重衰减 0，裁剪 1，裁剪前梯度 6.2971。392 个 LoRA 张量，20,185,088 个参数，覆盖 196 个投影矩阵。最大直接梯度误差 2.80e−9 以下，因果移位校验最大差 0，快照一致。载入保存权重后复算六段损失一致。verify.py 用本机 safetensors 比较每个张量，参数位移 0.00890031345。前后模式差异见结果。测试仅四项投影和掩码测试，不把本地通过当作 7B 收益。未用封存集。

## 本机复核

在项目根目录用 PowerShell 7。已有逐题记录和权重均已回传。检查输出目录要使用新名字。下列命令不启动 GPU 或 API。

~~~powershell
$o = "outputs/pa_opsd/tutor_inherit_20261216_r1"
$m = "scripts.experiments.tutor_inherit"
python -X utf8 -m pytest -q tests/test_tutor_inherit.py
python -X utf8 -m "$m.verify" "$o/verify_again"
python -X utf8 -m "$m.inspect_run" "$o/read_again"
~~~

inspect_run 读取本次已核验的 verify01。包内 GPU 入口分别是 bash run.sh capture01 和 bash run.sh smoke01，工作目录为各自阶段。它们依赖原联合 42 环境、已校验的权重与面板，不能在原目录重复运行。Windows 隐藏进程参数按顺序为 access hidden 运行根目录/access01，pack 运行根目录/panel01，ship hidden 运行根目录/capture01 start，review 运行根目录/update02，ship hidden 运行根目录/smoke01 start，retrieve hidden 运行根目录/smoke01 fetch。远端相对路径、反馈文本、权重和原始任务哈希绑定本次实例与样本。新实验需新目录并重核当前连接，不可自动重训。

使用 NTFS 透明压缩释放本地输出占用，未移除已有训练结果。此前两次相同的 tutor_switch 向量缓存校验后在 NTFS 上共用同一只读用途的文件实体，请保持归档不可变。未把硬链接当作独立备份。已核验远端归档、显存和进程，已发桌面提醒，用户尚未确认释放。

## 同模式回读，尚未在 7B 上执行

新增 [fork_probe.py](fork_probe.py) 用于复核原短批。独立于训练脚本，不能用原 ship.py 的 smoke 入口启动。已用 python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_tutor_inherit.py tests/test_tutor_inherit_probe.py 在本机检查，见[六项测试](../../../outputs/pa_opsd/tutor_inherit_20261216_r1/test02/test.log)。新测的是词元排名、并列、前文一致性及长短不同的前文下保护段定位。尚无真实前向分数。

若后续运行，在保留 capture01 和 smoke01 的同一远端运行根下新建独立目录 fork01，解开已核验的 smoke01/packet.tgz，另放入 fork_probe.py。使用与 run.sh 相同的环境和工作目录层级，仅运行下列零更新前向，另行保存日志和退出码。原始文件不可覆盖。

~~~bash
export PYTHONPATH="$PWD/../../grounded_opd_bupt_20261215_r1" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false AUTO_POWEROFF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python" -u fork_probe.py fork01
~~~

入口核对父子权重、固定面板和前后原稿哈希。父子均在 eval 模式下分别加载并审计，未计算梯度。使用原批首四人的普通提示、缓存和贪心解码，校验前四词与原归档逐词相同，再记录两名训练学生第 4 位原词和目标词的原始概率、排名和目标减原词的 logit 差。仅另行计算六项强制前文 CE 时使用修正标签。结果写 result/parent.json、child.json 和 done.json。任何对齐失败均停止。回读不测跨代能力，不能替代独立样本上的自由生成。
