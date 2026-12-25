# 同一批学生的历史陈述核对

[事前口径](PLAN.md) · [24 人首批](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/首批24人.md) · [逐条证据](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/detail01/逐条依据.md)

只用 tutor_agree20/sample01/frozen.json 锁定的 24 人公开输入、已生成的首答以及这 24 人本人严格在先的历史。脚本先按原标识从 JSONL 筛出这 24 人，再解析对应行。首批从 tutor_transfer20/initial01、tutor_loss20/b0_fit01、b1_fit01 的 result/responses.jsonl 加载。对每份检查公开提示、预测标记、解码词元、原文和 192 词预算。借用 readout 的词元校验函数，不进入既有读出评分程序。

各次按独立目录顺序执行。首批已运行以下命令。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 deal deck01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 lock deck01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 join deck01 score01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.detail score01 detail01
~~~

deal 后只查 blind.jsonl 和 cards.jsonl，不读 private 下的来源。以制表符在 marks.tsv 分开三位编号、标记、逐字引文和依据。早期历史里相同题号可能有正确与错误两次，不能由一次记录推翻另一次。图像占位缺失时不补图。记录个人过程或能力的判定与旧题本身的题面方法是两项。

|标记|含义|
|---|---|
|W、R|只有正确记录却说答错，只有错误记录却说答对或声称最终答案正确|
|Q|旧题关系或两题具体变化表述冲突|
|P|仅错的旧题仍被称赞或被说已掌握，不等于明确说答对|
|G、C、A|无过程证据的个人行为或判断，旧题具体错因，已掌握或熟练|
|M|严格早期找不到或指代无法核实|
|F、?、T、N|旧题可支持某种做法，无法确认图或类比细节，时间用语存疑，未断言旧事|

lock 检查全部编号和引文逐字存在。解盲前用 subtypes.json 沿首批八类细分 G、Q、R，并将该文件、lock.json 和 frozen.json 的 SHA-256 分别写到 sublock.json 的 types、lock、deck 字段。再 join 还原各组，detail 生成全部逐人表和计数。累计追加组时在 deal 后附先前已锁定目录，随后传新增组名和原始任务目录，多个先前目录用英文逗号连接。例如追加 live 可用 `deal deck02 deck01 live=feedback/live01`。沿用同人同文的锁定判断，其余打乱读新稿。既有目录保留，不更换 24 人分母。

## 追加 live 与本地训练信号复核

[24 人追加结果](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/追加live.md)保留所有 24 人的录入、来源回映和局限。[独立训练与公开首答核对](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/live_b0check02/实测复核.md)读取固定 B0 和 live 两份原始回传，核验完整训练 128 人及开发 140 人。二者分开归档，不以 24 人代替全组。没有新增模型生成、裁判或训练。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 deal deck02 deck01 live=feedback/live01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 lock deck02
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 join deck02 score02
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.detail score02 detail02
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.live live_b0check02
~~~

这些命令记录已完成的步骤。手工标记和锁定安排如上。只复算公开首答与训练检查时，可直接在最后一条用新目录名。未传参、目录已存在、校验失败均不覆盖旧输出。live.py 写入 tutor_feedback20_20261220_r1，含逐人 train.jsonl、public.jsonl、summary.json 和 verified.json。训练记录的 demonstration 中给每处卡外旧题号标出数字位置、CE 直接梯度范数和同长度完整前缀是否相同。首答记录的 outside 表示有卡外引用，within_wrong 表示出现只有错的旧题，after_wrong 另要求题号后有匹配的称赞词。trigger 沿用训练的首号规则，any_trigger 检查所有号码。以上都是检查提示和证据用的读数，不作官方评价。

## 追加 always

[同 24 人追加](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/追加always.md)按首批流程沿用同文判断。下列 triple 命令独立核验 B0、live 和 always 三组原始训练及部署记录，要求先前 live_b0check02 的代码和结果哈希保持不变。按当前题号对 140 人的配对差值做 10,000 次整组重抽，种子 42。详见[三组复核](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/triple01/三组复核.md)。重新复算请改用新的 triple 目录名。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 deal deck03 deck01,deck02 always=feedback/always01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 lock deck03
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 join deck03 score03
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.detail score03 detail03
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.triple triple01
~~~

## 追加 select

[第六组原 24 人核对](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/追加select.md)沿用三批已锁记录。P06 全文沿用稿 007，其他 23 份按前述方式新增判断。原始评分与其他审阅者意见未参与本轮。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 deal deck04 deck01,deck02,deck03 select=harness/select_fit01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 lock deck04
python -B -X utf8 -m scripts.experiments.tutor_history_claim20 join deck04 score04
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.detail score04 detail04
~~~

## 旧四组的 24 人发现样本

[独立方案](OLD_PLAN.md)和[发现样本结果](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/旧四组24人.md)保留原 24 人，读 dk_teacher128_20261220_r1 下 joint01、continue01、demo01、feedback01 的公开首答。各组依次为 h0、hc、hd、hf。单独打乱、核对和锁定，不改变前面主线的标签。先按 marks.tsv 和 types.json 标记，再 lock 和 join。old_replay 可在新输出目录中复算历史归属、提示词元和引证。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.old deal olddeck01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.old lock olddeck01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.old join olddeck01 oldscore01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.old_replay olddeck01 oldscore01 oldreplay01
~~~

## 另锁 116 人复核自然语言中的旧题

[预定口径](HOLD_PLAN.md) · [结果、实例和范围](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/旧两组116人.md) · [232 份完整证据](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/holdscore01/evidence.jsonl)

从同一开发输入去掉 24 名发现样本，核对余下 116 人的 hc、hd。两路都是原训练池固定 128 人的公开输入交叉熵续训。比较原正文和可用的 DeepSeek 示范，未另做模型生成、训练或计分请求。

下列前两条记录当时的操作，已运行的输入与盲判不覆盖。hold_deal 按同人同文去重，按随机密钥排序。先向 holdmarks01/b01.tsv 到 b20.tsv 录入编号、标记、证据题号、原文和依据，最后在 corrections.json 另存批间边界复核。hold_lock 在读取来源映射前只核私有文件哈希。labels.jsonl 保留 key 三位字符串与 D 布尔值，顺序等于 blind.jsonl。hold_score 要求登记的原始锁定哈希，先重建所有判断再读取映射。自行重新打乱产生的编号不能套用本次判断。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.hold_deal holddeck01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.hold_lock lock holddeck01 holdmarks01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.hold_lock replay holddeck01 holdmarks01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.hold_score holddeck01 holdmarks01 holdscore01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.hold_replay holdreplay01
~~~

只复核既有标签可单独执行第三条。重算最后两条时，分别将最后一个参数换为新目录名。hold_replay 从原始 holdscore01 回执和锁定盲判出发，以题号频数矩阵独立复算配对区间，同时核验两个原归档的实际训练目标和更新记录。按学生配对，以当前题号为单位重抽 20,000 次、种子 42。原 24 人与 116 人各自报告，绝不当作同一次预设抽样。
