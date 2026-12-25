# 同一前文教师复核与等权 EPI-OPSD 消融

在 D:/OPSD 下使用 Python，运行目录为 [teachcheck_20261221_r1](../../../outputs/pa_opsd/teachcheck_20261221_r1/)。下列是执行记录，复跑另建运行目录和标签，旧结果仅作只读复算。保留原始预测、控件、逐人审阅、日志和失败，禁用 AutoDL 关机。

## 第一步，三种输入只换教师

固定第一轮 SFT420、128 人和已有贪心原文。原稿每批 12 人，192 词元。复用 DK 纠错以前的学生自写稿，未把 DK 判断放入学生输入。[旧备课](../../../outputs/pa_opsd/main24_20261221_r1/equal_fit02/payload/fit.jsonl)和[核验交付稿](../../../outputs/pa_opsd/reliable128_20261221_r1/final01/fit.jsonl)均已存在。教师 A 只看公开输入，B 加旧备课，C 加核验后的备课。B 仅作历史诊断。第 43 人用原稿的公共卡，和第二轮 420 人旧版卡有一条记录差异。清单与输入证据见 panel01。外置预测不重训。

先定位首次历史回顾用语、手工标记的早期数学关系或切入词、能定位到的首个提问分句。它们是前文截断位置，不保证对应首个错误。无问题位置保留缺项。只将该位置以前的真实文字送入各条件。读取三种分布的首选词，以它为下一词，随即只给公开输入及续写后的前文贪心生成。总长 192，4 人一组，相同分支复用，每批最多 8 条。只有局部单个词的干预，不能推算完整 KL 的效果。

先做 4 人零更新短批再跑 128 人。按人打乱不同分支，北邮 deepseek-v4-flash 匿名核对新增文字。只审分叉处，三组相同的分支差计零。无新增事实或数学错误、未代答且可操作才通过。前文已有的问题单列，不强求教师修复无法改写的前文。无图未决与失败差值给最坏和最好界。按人平均各不重复位置的变化，再按 57 题聚类重抽 20,000 次，种子 42。属于辅助诊断，不能代替独立教学首答。一次模型盲审有漏判风险。

## 第二步，四个训练条件

均从第一轮 SFT420 出发，使用同一份 128 人核验后示范。A 纯示范 CE。B 为示范 CE 加只读公开输入的教师 KL。C 为示范 CE 加核验备课教师 KL。D 与 C 区别仅在由冻结初始模型采样。B、C 的当前学生在线采样。CE 由示范正文和 EOS 监督，KL 只在采样稿上，逐位置全部等权，分支各半，诊断不回传。种子 42，4 人一批，32 步，学习率 5e-5，温度 0.8，top-p 0.95，采样与部署各最多 192 词元。短批四组各更新一步且检查四人部署回复，正式重新从头加载。开发 140 人，92 题，无特权，批量 4，贪心。官方 Content 四项平均，ba40af3b9e976f5960c42a15a645c0e9c3a7d718，北邮 deepseek-v4-flash。共享相同人、相同提示及原文的评分。四组共用请求账本，盲审最多 180 次，正式评分最多 820 次，总计含重试不超过 1000。正式结果缺分给 1–5 界，按人配对按题聚类。外部诊断单项离线复核，裁判请求为 0。

## 入口

```powershell
python -B -m scripts.experiments.teachcheck.plan
python -B -m scripts.experiments.teachcheck.panel panel01
python -B -m scripts.experiments.teachcheck.points points01
python -B -m scripts.experiments.teachcheck.start remote access access01
python -B -m scripts.experiments.teachcheck.start remote run probe01
# 也可以运行 start watch p0_full01 上游PID blind01，二选一
python -B -m scripts.experiments.teachcheck.start blind p0_full01 blind01
# 三份匿名复核的输入和投票保存在 secondread01。先确认每个分叉的人都有判读
python -B -m scripts.experiments.teachcheck.second second_summary01
python -B -m scripts.experiments.teachcheck.start remote run train01
python -B -m scripts.experiments.teachcheck.start idle train01 idle01
python -B -m scripts.experiments.teachcheck.start grade train01 grade01
```

所有运行的状态以运行目录各次实际回执为准。首次连接核定 device.json，再验基座、父代、队列、无窗口 SSH 和 SCP。短批与全量分别独立建包，校验返回 tar 和各文件哈希。带锁排队，回传完毕后核验空闲并提醒手动释放。封存集未调用。

## 本次双卡运行

上面列出基本顺序。本次用 watch 等零更新回传，用 after 等训练结束。训练在独立匿名判读覆盖 91 人后启动，网络判读并行。首轮盲评有 14 人缺结果，start retryblind blind02 仅补未完成的人。原始失败、两次请求账本及合并后的分数保留。补评把最大回复长度从 1,800 调到 4,600。按人汇总的三份复核各自覆盖不同样本。

用户确认第二台已开启后，第二路在 C 运行期间接手 D。address02 和 address03 连接失败，address04 成功。先用同一组四人复现 D 的一步更新、采样和首答，再允许正式训练。A/B 先评分，C/D 回传后复用同一账本补齐。以下列出双卡期间使用的入口，端口和进程号要按当次回执设置。已有目录不得重放。

```powershell
python -B -m scripts.experiments.teachcheck.start after train01 $firstPid 01
python -B -m scripts.experiments.teachcheck.start overlap train01 $firstPid overlap01
python -B -m scripts.experiments.teachcheck.start card $secondPort address04
python -B -m scripts.experiments.teachcheck.start other address04 01
python -B -m scripts.experiments.teachcheck.start merge train01 $firstPid $secondPid $afterPid
```

第一次单卡入口在 D 的已提交命令校验处中止，after 随之退出。merge 按设备分别校验已返回的四组并触发 grade 和两路 idle。D 未重跑。后续 train 已支持等待另一张卡拥有的 D，merge 新增显式 after 进程号，避免重复启动。双卡回执见 dual01/short.json 和 train01/full.json。修订后的调度分支未另开 GPU 重跑。

## 无需 GPU 的补充分析

在同一目录下用空闲的输出标签复算。devblind 随机排列四份回答并分给三位独立审阅者，auditdev 读取已归档的 devread01 人员分派和标签。timing 按可见历史确认措辞指向和时距。opening 在三种教师完全相同的前三个回复词元后，读取留存的下一词分布，同时核对训练曝光。opening01 及 opening02 的差异仅为后者同时记录输入中有无原词。所有事后统计均不改官方分数。

```powershell
python -B -m scripts.experiments.teachcheck.devblind devread01
python -B -m scripts.experiments.teachcheck.auditdev devcheck01
python -B -m scripts.experiments.teachcheck.timing timing01
python -B -m scripts.experiments.teachcheck.opening opening02
python -B -m scripts.experiments.teachcheck.review grade01 review01
```

review 只读检查四组各 140 份首答与正式评分，核对逐题原文、四维均值、五个配对差值、学生梯度、有效权重改变量和请求账本。结果在 review01/audit.json。report prepare 和 report publish 分别用于准备和复核后写入现有研究路线报告，后者检查原文件哈希及编辑锁。程序不修改幻灯片。
