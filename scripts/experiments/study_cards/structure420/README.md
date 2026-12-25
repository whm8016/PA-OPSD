# LongTutor 训练侧数学结构与题对核查

入口为 [build.py](build.py)、[verify.py](verify.py)、[compare.py](compare.py) 和 [test_page.py](test_page.py)。本次结果保存在 [structure420_20261219_r1](../../../../outputs/pa_opsd/structure420_20261219_r1/)。脚本在 D:/OPSD 根目录执行，Python 3.13 标准库即可完成构建、回放和旧卡对照。页面测试另需本机 Playwright 与 Chrome。每个命令的输出目录必须全新，保留失败运行。下列命令使用新的示例目录。

~~~powershell
$dest = 'outputs/pa_opsd/structure420_20261219_r2'
$code = 'scripts/experiments/study_cards/structure420'
python -B -X utf8 "$code/build.py" "$dest/build01"
python -B -X utf8 "$code/verify.py" "$dest/build01" "$dest/review01"
python -B -X utf8 "$code/compare.py" "$dest/build01" "$dest/cards01"
python -B -X utf8 "$code/test_page.py" "$dest/review01" "$dest/ui01"
~~~

## 取数和边界

- 只在固定 sft_memory_first.jsonl 的 420 行上遍历，将原始消息中 INTERACTION HISTORY 和 CURRENT QUESTION 两段按题号、时间、结果拆开，不使用标注回复、参考理由或预测诊断挑旧题。每人 199 个位置。核对 step_state_20261218_r1 的训练题白名单与 handoff03/release 的同人、同题、同截止时刻。题库仅取这 5,103 个题号的静态题面。恒按时间严格小于本题过滤，去掉同题重做，同题不同次出现保留在证据数组。混合正误、同簇或材料有问题时不推选为成功证据。
- 继承旧版 items.jsonl 的完整路径、数学表达式、角色、条件、所求和解法 Q 字符串。旧表 683 道里 477 道在本训练范围内，沿用 keys02 的已核验标记。roles.tsv 仅作补充，不单独触发迁移。focus.psv 负责 112 道当前题，history.psv 补充历史结构。题面与旧版结构并存。checks.py 提供单题数值、枚举、图形重建或选项核对。有定性判断按选项语义核对。没有重复认定数值相同就能证明关系正确。
- links.psv 是逐题指定的运算族，types.psv 是共享步骤与条件，curated.psv 是有方向的旧题到当前题的逐对说明。通过真实作答索引查找，而非构造学生。先检查逐对说明，再检查同主关系、列明的跨类步骤、和倍到整除的份数关系。明确区分同簇复现和暂停。知识标签仅触发候选复查。并未穷尽所有可能的跨类型联系。题对记录的是潜在的数学联系，未经独立教师双审，不能直接用作教学效果标签。对于题型发生变化的情况，允许只共享一个步骤。
- 同一学生对同一历史题只保留一行及所有原作答。排序先按用途，再优先同一步骤、逐对说明和最近记录。排序只为网页阅读便利。当前题的追问可单独使用。历史题对应的问法需检查正误，只有 positive 可作为答对经历，negative 只表示该次错误，mixed 为相互矛盾的证据。没有合格候选就直接处理当前题。历史作答没有步骤标签。
- verify.py 采用与构建不同的原始记录解析方式，逐条比较时间、正误、原始位置、题号、分母与候选用途，检查重复、同刻记录、矛盾、违规引用和网页数据。compare.py 仅对齐 router_content_opd_20261212_r2/packet/train.jsonl 的同一批 420 条公开输入，比较候选可见性。test_page.py 离线遍历全量页面。
- 本次未改模型、训练或推理代码。没有加载权重、更新参数、裁判请求或封存集评测。没有改动旧索引与正式 Harness。所有输出仅用于课题组内部备课或分析，禁止把 teacher_only 或 audit 整包拼进部署提示。数字索引仅供程序回查。

## 本次运行

build01 完成首轮关联。build02 补全同路径及同叶标签余项。build03 加入跨类候选、拒绝原因与补查题。review01 发现旧表图片未计入图片散列清单，未发布。build04 将沿用图也纳入清单，review02 重新完成全量独立解析回放并构建页面，ui01 验证交互，cards01 对照原卡。build04 是保留的最终版本。各次原代码和配置、结果或失败原因在各自目录。示例页面对外隐藏样本身份键，训练索引文件保留原键以便同题同人核对。
