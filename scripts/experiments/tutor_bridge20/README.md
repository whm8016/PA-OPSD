# 旧稿已知错误处的概率与实际重写

[约定和比较方向](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/同稿概率与改对.md)在两路完整前向启动后、验收前追加。主比较为同一份数学定位理由相对等长通用提示。见 [原稿前向](../tutor_critic20/README.md) 和 [实际续写](../tutor_rewrite20/README.md)。只在本机交叉已经锁定的检查结果，不做模型调用。

~~~powershell
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_bridge20.py
python -B -X utf8 -m scripts.experiments.tutor_bridge20 bridge01 score01
~~~

第一个参数是新目录名，第二个参数是 rewrite01 内的已锁定评分目录。要求 pressure01 和 rewrite01 全部通过原入口验收，且已生成不可回写的判读。逐人核对训练行号、原稿词元、同一学生、题号及题干簇、切口、反馈可用性和主对照的逐字意见。错误片段概率差以百分点计，绝对值不大于 0.000001 视为平。重写取严格通过。核对与两边既有统计的边际计数完全相同。37 为完整分母，18 和 28 是两个子集。

[输出根目录](../../../outputs/pa_opsd/tutor_loss20_20261220_r1)下的新目录包含 pairs.jsonl、summary.json、概率与重写.md、入口和散列。初步测试使用原始输入和构造输出，[8 项通过](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/bridge_test01/pytest.log)。原稿教师多看联合备课，续写从更早的前文开始。表中两次读数只能用于描述，不验证因果、自动纠错或学生已学会。


## 续写盲读的第二次核算

[补充约定](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/两次独立读续写.md)在两次判读锁定之前登记。两次分别按 [blind 入口](../tutor_rewrite20/README.md) 生成 marks01.txt 对应 score01、marks02.txt 对应 score02。复用同一 blind.jsonl，不共享标签。两份 verified.json 都存在后运行。复算时换输出标签。

~~~powershell
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_bridge20_readings.py
python -B -X utf8 -m scripts.experiments.tutor_bridge20.readings tworeads01
~~~

输出到本次 tutor_loss20 的独立目录。报告同时列出去重、未去重的二元一致率和 Cohen κ。分项用各次判读分别统计，判定不同的原话和理由在 differences.jsonl。两次均通过只作敏感性核对。


## 经验在另一批题目上的两次复读

[事前登记](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/换题经验双审.md)与[原主比较](../tutor_admission20/PLAN.md)分开。主会话按[盲读入口](../tutor_admission_review20/README.md)调取一套 deck01，两个会话分别锁定 marks01、marks02。对应生成 score01 和 score02。下列本机指令复查两次锁定、147 人三组正文与人号的配对、机器规则边际数、逐稿判断和两次都认可的具体旧题号。回放时最后一个参数使用新目录名。

~~~powershell
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_bridge20_admission.py
python -B -X utf8 -m scripts.experiments.tutor_bridge20.admission admissionpair02
~~~

结果在本轮 tutor_loss20 的相应目录。paired.jsonl 保留去重回答、两次阅读与对应的引句。summary.json 有逐人同题交集和按题干簇重抽的结果，经验双审.md 列出全组分母和局限。


## 另查生成有没有正常结束

`python -B -X utf8 -m scripts.experiments.tutor_bridge20.ending ending01` 只用于本轮已核验的 W 两次阅读。沿原始输出逐一核对末词与停止词表，核对所有去重标记和正文，保存每组 37 人和共同去终值 18 人的附加计数。未生成停止词的稿仍保留在分母。结果在[续写结束](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/ending01/续写结束.md)。这是读完主结果后的补查。


## 看五种提示的实际文字

[离线对照页](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/revision01/错稿怎么改.html)展示 37 名学生的题面、原稿、错句、5 种实际提示和续写、是否回退、两次判定原话。附加结束词条件单列。默认示例原编号 115，训练原编号从 0 开始。页面不带内部学生标识，无外部请求。筛选正文不会改变统计的分母。程序读取 pressure01、rewrite01 及首读、复读、tworeads01、ending01 的回执和正文。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_bridge20.examples revision01
python -B -X utf8 tests/verify_tutor20_rewrite.py outputs/pa_opsd/tutor_loss20_20261220_r1/revision01/错稿怎么改.html .codex_tmp/tutor_loss20/revision01
~~~

复算需用未占用的新标签和检查目录。后一个命令用本机浏览器无窗离线检查全部 185 个后缀、两份理由、回退及五种宽度。


## 同样的审稿意见，导师采用了吗

`python -B -X utf8 -m scripts.experiments.tutor_bridge20.opinions opinionlink01` 在两次审稿意见复核和两次续写判读均已锁定后做补充统计。核验两路原文、意见与续写对应的学生、当前题、训练原编号和来源均相同。引文逐字包含原错只是较窄的文字观察。两路评分的目标不同。结果见[28 人逐项配对](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/opinionlink01/意见与续写.md)。
