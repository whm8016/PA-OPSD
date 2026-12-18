# 两个冻结评分模型如何选择 7B 教学回复

[预案](../../../../outputs/pa_opsd/dual_read_20261216_r1/预案.md) · [跨起点复核](../../../../outputs/pa_opsd/dual_read_20261216_r1/复核约定.md) · [训练约定](../../../../outputs/pa_opsd/dual_read_20261216_r1/自然偏好校准.md) · [分折](../../../../outputs/pa_opsd/dual_read_20261216_r1/校准分折.md) · [结果](../../../../outputs/pa_opsd/dual_read_20261216_r1/结果.md) · [审阅](../../../../outputs/pa_opsd/dual_read_20261216_r1/审阅.md)

本地离线实验，不替换写作入口。依赖仓库当前的 PyTorch、NumPy、SciPy、scikit-learn、accelerate、tokenizers 和 transformers。使用本机已有 eth-nlped/Qwen2.5-1.5B-pedagogical-rewardmodel（b1cf3e32），系统指令来自 math_tutor_opd/score.py。数学分从 step_guard 和 tutor_switch 的冻结 Skywork 1.5B 回执读取。输入为 lesson_rank 的六稿、plan_bridge 的具体备课和空提示各两稿、tutor_switch 的训练三稿。需要上述同级归档及各自模型、标签、候选生成和判分回执，不能仅用本目录重建。旧内容评分只在 evaluate 和 apply score 阶段接入。

在仓库根目录运行。使用 CUDA_VISIBLE_DEVICES=-1、HF_HUB_OFFLINE=1、TOKENIZERS_PARALLELISM=false、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=10、ONEDNN_PRIMITIVE_CACHE_CAPACITY=16、DNNL_PRIMITIVE_CACHE_CAPACITY=16。Windows 使用隐藏进程，逐阶段重定向标准输出和错误，收到完成回执再进入下一项。复跑须在 ped.py 和 freeze.py 中另设同级全新 BASE，并复制四份约定和保存源码，不能覆盖原记录。Python 需开启断言。下面各行是模块和参数，命令前加 `python -X utf8 -u -m scripts.experiments.study_cards.dual_read.`，点号后紧接模块名。

~~~text
ped short probe01
ped full ped02
freeze freeze01
train_read train01
calibrate short short01
calibrate full fit01
apply freeze apply01
evaluate score01
apply score cal_score01
audit audit01
~~~

原运行 ped01 在第 472 份 CPU 内存不足，本次用 `recover ped02` 接续，本行只适用原中断现场。新跑直接用上方完整前向命令。原记录保留未完成的 ped01、输入、逐题结果、错误和恢复方式。ped02 约束为完整 860 份，训练 231 份独立存放。模型从两个 safetensors 分片按 F32 只读映射，逐张量转 BF16，权重文件和运行前后参数分别核验。两个大模型不同时加载。训练分和开发分目录不同。

freeze.select(refs, m, p, h, origin) 只需要每稿的异题编号列表、数学分、教学分、正文摘要及起点。原实验始终把六个真实候选放在固定顺序，换起点使用同一函数重算。含图不调用选择，保持起点。freeze01 和 apply01 写逐人选择，score01 写四维均分与审核标记对照，cal_score01 写训练方案的分数。audit01 用秩、逐人系数和独立梯度公式复算。配对差按同一缺分来源抵消。各分母见机器可读结果。

测试命令为 `python -m unittest discover -s tests -p test_dual_read.py`。

同前缀 `view view02` 导出 [140 人选稿核对页](../../../../outputs/pa_opsd/dual_read_20261216_r1/view02/教学选稿.html)，本地打开即可。以 Node 执行本目录的 test_view.js 并传入 HTML 路径，可检查筛选、切换、逐人原文和分差显示。该测试模拟页面事件，不评估浏览器排版。

另外两项事后复核同样用上述前缀。 `sensitivity sensitivity01` 检查逐题贡献、去除极端题的差值以及 2 至 6 份候选全部子集。 `within within01` 只比较主方案已选出的 41 名学生，单看教学或单看数学替换原稿。两者均只读取冻结回执，不重新选参数。
