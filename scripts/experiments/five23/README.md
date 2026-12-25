# 完整示范、首错和同源教师的五组首答实验

[方案与分母](../../../outputs/pa_opsd/five23_20261221_r1/设计.md) · [结果目录](../../../outputs/pa_opsd/five23_20261221_r1/) · [固定清单](../../../outputs/pa_opsd/five23_20261221_r1/data01/verified.json) · [对照组和原模型逐人核验](../../../outputs/pa_opsd/five23_20261221_r1/paired01/verified.json)

固定 420 SFT 适配器。复用 A、B、D 训练与已评分 140 人首答，B1 为原项目全序列联合训练对照。D 沿用既有在线版 16 人单点、112 人整段回退。C、E 共同使用 36 条原有纠正、128 份完整示范。92 份只有示范。只更新学生 LoRA，个人平均后每批四人。封存集关闭。

已用命令如下。输入带有学情及历史答题信息，原文留在项目目录。每次使用新运行根，不能覆盖既有编号。Windows 远端协调进程经 start 隐藏启动。先复核端口、公钥、UUID 及设备锁，包内静默 SSH 和 SCP 使用原代码。技术短批先于同版正式运行。

~~~powershell
python -B -m scripts.experiments.five23.start check access01
python -B -m scripts.experiments.five23.run prepare data01
python -B -m scripts.experiments.five23.baselines paired01
python -B -m scripts.experiments.five23.reader view01
python -B -m pytest -q tests/test_five23.py
python -B -m scripts.experiments.five23.start run probe_smoke01 probe_fit01
python -B -m scripts.experiments.five23.start run blend_smoke01 blend_fit01
python -B -m scripts.experiments.five23.start run local_smoke01 local_fit01
python -B -m scripts.experiments.five23.reader view02 blend_fit01 local_fit01
python -B -m scripts.experiments.five23.start finish idle01
~~~

[run.py](run.py) 绑定原始输入、旧稿、备课、短批与正式版，使用设备队列。[probe.py](probe.py) 在冻结的 420 模型上对同前文、同新旧分支测提示前后的变化，载入的正确步骤直接出现于教师提示，因此只是可读性检查。92 份无目标的记录保留公开首词分数。没有让 DK 重新生成或评分。

[learn.py](learn.py) 将两种 CE 逐段平均，把局部正向 KL 限在当前学生采出的下一段，长度至多与已核对动作相同。22 人在称呼后开始，若当前稿无该称呼，按首个动作从空前文起算。14 人的更长前文须逐个词吻合，否则回退 C。学生从不读新增提示。固定教师在完全相同的学生词前文上接收额外核对理由与 DK 正确动作。可见的旧稿后缀不作为 KL 标签。没有原稿首错的再次在线审查，窗口可能包括不同措辞，实际是否修正需要看开发首答。[verify.py](verify.py) 核对分支、直接梯度、学生变化、固定教师、部署输入及诊断。技术短批重载生成的四条只验收，不报效果。实际训练以 verified.json 为准。

[baselines.py](baselines.py) 对齐开发回复、固定预测、同一裁判的官方分数和首轮本机标签。数学与引导限 86 人，其余 54 人含图片占位。独立批次的首次 AI 判读可能漂移，不能视为人工金标。Content 取历史、策略、连贯、易懂均分，另存综合。只读原有判分。开发多次探索、单个种子，区间仅反映对题号成簇进行配对重抽的不确定性。[reader.py](reader.py) 本机生成逐人对照页面，空白分数不填补。

## 2026-12-21 断点与核查入口

[结果与审阅](../../../outputs/pa_opsd/five23_20261221_r1/结果.md)。上面的 local_fit01 仅见到 32 步与生成 60/140，暂时不要执行两组 reader 和 finish。采样时来自当前模型的前文不一定重现原错误。按用户要求先查清实际改善，再决定是否需要付费评分。现有组件 inventory 只核算待评条数，不发请求。

~~~powershell
python -B -m scripts.experiments.five23.sources input02
python -B -m scripts.experiments.five23.reader viewC01 blend_fit01
python -B -m scripts.experiments.five23.trace refsC01 blend
python -B -m scripts.experiments.five23.blind prepare reviewC01 blend_fit01
# 对照盲读口径标注全部文字首答，保留原文与每人理由。单组判读者知道组别。
python -B -m scripts.experiments.five23.blind report reviewC01 checkC01
$env:PYTHONHASHSEED='0'
python -B -m scripts.experiments.five23.inventory dry02 blend
python -B -m scripts.experiments.five23.progress interrupted01
~~~

恢复先查项目共享盘 opsd-bupt/runs/adaptive_five23_20261221_r1/local_fit01，检查 send.tgz 与本地哈希一致，查看 run.log、exitcode、result/adapter 和结果行数。相同实例的原监控能继续从已有包收取，避免再开写入者。更换实例须按规范重新核对当前端口、设备身份与公钥，再只读回传旧包。若旧生成中途停止，先查适配器与训练回执，重载短批后按原协议重做缺失的开发批次，保留完整旧输出，避免在批次中间续接。禁止把先前的进度当成本地评分。原包持有旧设备编号，不能让新设备冒充旧设备。

## 2026-12-21　E 组从已保存的 LoRA 补全首答

[入口](recover.py) 只用于该断点。原 GPU 训练完毕后进程中断，未收到原退出码。共享盘归档 recover01/saved.tar 先校验远端摘要及每个成员。保留旧 bind、原始 72 份及 32 步记录，恢复另用 regen01。原卡与恢复卡 UUID 分开登记。脚本仅用于已核对端口及设备的本次重载，不可用在新实例。不得在已有目录重发。

~~~powershell
$env:PYTHONHASHSEED='0'
# 原始执行记录，已有结果无需再次启动。重载时先重放完整的最后一批，再补 68 人。
python -B -m scripts.experiments.five23.recover start regen01
# 等待 receipt.json。merge 会核对原包、重放、逐人输入、梯度和回传摘要。
python -B -m scripts.experiments.five23.recover merge regen01
python -B -m scripts.experiments.five23.trace refsE01 blend local
python -B -m scripts.experiments.five23.blind prepare reviewE01 local_fit01
# 按与 C 相同的口径读 86 份，保留 marks.txt，单组读者知道方法。
python -B -m scripts.experiments.five23.blind report reviewE01 checkE01
python -B -m scripts.experiments.five23.paired_recovery pairedE01
python -B -m scripts.experiments.five23.reader viewE02 blend_fit01 local_fit01
python -B -m scripts.experiments.five23.inventory dry03 blend local
~~~

merge 使用重载实测的投影变化与原始逐步记录，单列恢复回执，原 done.json 和原退出码保持缺失。恢复 0 更新，原训练 128 人，部署 140 人，未重新送评。[结果与逐人核查](../../../outputs/pa_opsd/five23_20261221_r1/结果.md)。E 只检验反馈变量，不替代双循环经验验证与继承。
