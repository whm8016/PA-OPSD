# 数学偏好训练与教学时间核验

[训练预案](../../../../outputs/pa_opsd/math_weight_20261216_r1/预案.md) · [已完成的时间诊断](../../../../outputs/pa_opsd/math_weight_20261216_r1/时间诊断.md) · [全部原稿](../../../../outputs/pa_opsd/math_weight_20261216_r1/view01/引用与时间.html) · [日期干预设计](../../../../outputs/pa_opsd/math_weight_20261216_r1/时间干预约定.md)

## 数据和对照

math_weight_20261216_r1 使用 lesson_rank 的实际 420 人训练提示及六组在线采样词元，开发为固定 140 人原卡。pack.py 验证历史时间、学生与当前题互斥、提示与原始词元对应，只有两稿均有终止符、引用卡内确定答对的同一异题序列、词元分歧在引用之后才配对。由固定规则筛出 92 对，33 题 65 人训练，9 题 27 人保留。后者未参与本次追加更新，原联合 42 曾训练过这些学生，不能称为全新样本。历史采样来自不同训练时刻，不是联合 42 最终权重重新在线生成。

readout.py 在隔离进程复用 dual_transfer 读出，固定 Skywork 1.5B，CPU 零更新。首份是旧回放，用于核对模型，不进入训练。panel.py 只把 184 份训练稿的数学末步分与同一学生同一稿件绑定。learn.py 对同一批量中每人两份稿件从首处分歧词元到原终止词元各自取词均 CE。等权为 0.5 和 0.5，数学高低为 0.9 和 0.1，最后按实际学生数平均。监督来自原生成的后文，评分仅确定权重。共同前文含题号，没有直接 CE。前文仍参与后文条件计算，没有显式梯度保护。没有直接诊断 CE、金标、教师 KL 或新格式损失。仅更新 default LoRA，snapshot 独立用于核对。起点为 NF4 Qwen2.5-7B-Instruct 和原联合 42，种子 1216，关闭 dropout。首个有效预测位置是提示长度加分歧序号减一。验证器偏好和 27 人保留题读出均不能替代官方 Content。

## 本地复算

在仓库根运行。依赖现有 Python 环境和原模型缓存、上游输入、旧运行目录。复跑时使用新的同级输出目录和保留原样的预案，按实际目录修订 pack.BASE 以及 ship.py、run.sh 中的目录核验，保留历史。每个阶段单独记录命令、标准输出和错误，断言开启。以下首列为模块后缀，前缀为 python -X utf8 -u -m scripts.experiments.study_cards.math_weight. 。Windows 使用隐藏窗口启动外层进程。冻结评分需 CUDA_VISIBLE_DEVICES=-1、HF_HUB_OFFLINE=1、ONEDNN_PRIMITIVE_CACHE_CAPACITY=16、DNNL_PRIMITIVE_CACHE_CAPACITY=16、TOKENIZERS_PARALLELISM=false、OMP_NUM_THREADS=10、OPENBLAS_NUM_THREADS=1。

~~~text
pack pack01
readout math01
panel panel01
chronology clock02
time_audit timeaudit02
sensitivity sensitivity01
time_view view01
clock_panel clockpanel01
freeze_eval lookup lookup01
~~~

另用 python -m unittest discover -s tests -p test_math_weight.py 及 node scripts/experiments/study_cards/math_weight/test_view.js 运行目录/view01/引用与时间.html 运行目录/timeaudit02/all.jsonl。chronology.py 用全历史检查“刚才”，time_audit.py 另从原始消息提取时间和正误，同时看六个额外来源。clock01 与 timeaudit01 保留首次精度问题，clock02 与 timeaudit02 为修复后结果。sensitivity 检查 1、7、30 天。时间诊断在数学训练设计之后增加，不反向改动样本或损失。

## 北邮与回传

只在已核实当前实例、公钥和用户安排后运行。ship.py 复用 skill_evolution.transfer 的无窗口 SSH 与 SCP，以及 tutor_repair 的模型加载、权重核对和原卡生成。先用 tutor_inherit.access hidden 运行目录/access01，再用 ship hidden 运行目录/checkNN check 进行实际传输核查。每次 start 在远端新建同名目录，检查空闲状态后才运行，不自动关闭资源。保留本次 smoke01 启动被占用拦截的日志。已归档脚本 queue_start.py 中 smoke02 的 queue 操作只适用于本次已经确认的前序作业 5244，其他实例不得照搬。已有 launch.json 时使用 watch 继续回传，不能因断连重新提交。

- 真实短批用 ship hidden 运行目录/smokeNN start。回传后 audit audit_smoke01 smokeNN 和 diagnose diagnosis_smoke01 smokeNN，复算直接梯度、参数位移、保存重载、无特权生成和诊断单项离线复核。两组都通过才可开正式训练。
- 单独的零更新探针用 ship hidden 运行目录/probeNN start，再 probe_stats probe_stats01 probeNN。两种已核验的权重各对五种输入读下一词，原卡及延迟卡另生成 16 词元。先四人后全量，无裁判。
- 正式阶段用 ship hidden 运行目录/fitNN start。回传后 audit audit_fit01 fitNN、diagnose diagnosis_fit01 fitNN、mechanism mechanism01 fitNN audit_fit01、chronology clockfit01 mechanism01。free_read pack free01 fitNN audit_fit01、readout math01 free01、free_read freecheck01 free01 math01 检查无图回答的同源验证器分数。freeze_eval model_queue01 fitNN audit_fit01 仅构造离线队列并保留旧失败。正式两组只允许生成一次原卡回答，任何新增语义调用须另行获批。
- 每个阶段的完成证据是本次实际退出码、回传哈希和审阅结果，未回传的作业不能以命令或计划视为成功。

## 本轮实际执行和官方复算

[正式结果](../../../../outputs/pa_opsd/math_weight_20261216_r1/结果.md) · [日期探针](../../../../outputs/pa_opsd/math_weight_20261216_r1/日期探针.md) · [V9 增页](../../../../outputs/pa_opsd/math_weight_20261216_r1/研究路线第133至134页.pdf)。实际阶段为 smoke03、fit01、probe01，均已回传复核，正式 Content 完成。smoke01 和 smoke02 启动检查发现其他作业，没有启动 GPU 计算。smoke03 的 after 依赖此前已经结束的 order01，仅供本次历史复现。新的状态查询有单独超时，重连复用原 launch.json。readout 的 free01 阶段只做数学模型的 CPU 前向。另有 free_audit freeaudit01 fit01 mechanism01 clockfit01、omission omission01 mechanism01 clockfit01、probe_cases probe_cases02。首版 probe_cases01 保留导出时报错的同名字段。

本轮 273 次授权已用完。旧评分只做离线复核，不重复提交。grade.py 通过原始官方提示和解析，先以 --check 做离线测试，未使用真实评分结果作为模板。Windows 静默运行用 hidden.py，首次直接启动被控制台断言拦截，未建立提交目录。真实入口将每次请求单独留痕，不重试。运行目录下的评分约定和授权摘要只对应本轮。已有原文、评分与请求时，另建本机输出目录，依次使用下方模块后缀。

~~~text
evaluate model_stats_again
recheck model_stats_again
post post_again model_stats_again
comparison answers_again model_stats_again
~~~

复核脚本重新读入同版旧索引、重建去重队列。按样本和同一来源先合并缺分系数，再取端点。recheck 将 270 份返回原文重新传给原官方解析器，模拟客户端只返回归档内容，无网络调用。另用 node scripts/experiments/study_cards/math_weight/test_answers.js 运行目录/answers01/单次生成与评分.html 运行目录/mechanism01/free.jsonl 运行目录/model_stats01/paired.jsonl 核验原文和分数。
