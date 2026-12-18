# LongTutor 教学顺序与跨代更新

[预注册](../../../outputs/pa_opsd/tutor_order_20261217_r1/预注册.md) · [原始示范和筛查](../../../outputs/pa_opsd/tutor_order_20261217_r1/复核与筛选.md) · [训练细节](../../../outputs/pa_opsd/tutor_order_20261217_r1/训练设定.md) · [结果](../../../outputs/pa_opsd/tutor_order_20261217_r1/结果.md) · [审阅](../../../outputs/pa_opsd/tutor_order_20261217_r1/审阅.md)

## 试验内容

真实普通输入为既有 live3 学情卡。H 写所选旧题和结果，M 表达本题关系，Q 给下一步问题。HMQ 与 MHQ 在同一分词器上须完全匹配逐段拼接，防止调换措辞、长度或边界。两次教师强制前向使用同一套待训练参数，在同一目标段上比较前面有另一段与没有时的平均负对数似然，剔除通用开头和结尾标点。优先把受另一段帮助较少或干扰较大的段放第一。动态路径每轮重新比较，冻结复用初次决定，另两个固定 H 或 M 在前。全部用完整序列交叉熵，含标点、句首和 EOS。没有训练分类器、没有特权教师 KL、不在生成后改稿。原稿盲核使用 tutor_admit 的额外评分，未替代官方 Content。

## 入口与归档

从仓库根目录运行。旧目录只读，历史命令用于说明入口。复跑必须新建目录和实例绑定，先核实哈希、端口及评分阶段授权。旧快照依赖 tutor_lineage、tutor_transfer、tutor_combine、tutor_admit，均保留原目录。运行脚本加载 engine、learn 和 task，核对源文件哈希。远端 worker.py 由 ship 打包为独立入口。Windows 使用隐藏 SSH/SCP，运行前单独验证。weights 是指向本机用户 OPSD 缓存的目录联接。最终核对回传及空闲后由 handover 提醒用户手动释放。

~~~powershell
$m='scripts.experiments.tutor_order'
$h='scripts.experiments.tutor_admit'
$b='outputs/pa_opsd/tutor_order_20261217_r1'
python -B -X utf8 -m "$m.bank" hidden "$b/panel01" freeze
python -B -X utf8 -m "$m.origin" hidden "$b/compose01" compose
python -B -X utf8 -m "$m.bank" hidden "$b/compose02" compose
python -B -X utf8 -m "$m.review" hidden "$b/review01" compose02
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.pack" "$b/fit01_in" read
python -B -X utf8 -m "$m.ship" hidden "$b/fit01" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit01" audit fit01
python -B -X utf8 -m "$m.pack" "$b/fit04_in" short
python -B -X utf8 -m "$m.ship" hidden "$b/fit04" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit04" audit fit04
python -B -X utf8 -m "$m.retrieve" hidden "$b/pull04" fit04
python -B -X utf8 -m "$m.pack" "$b/fit05_in" train
python -B -X utf8 -m "$m.ship" hidden "$b/fit05" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit05" audit fit05
python -B -X utf8 -m "$m.retrieve" hidden "$b/pull05" fit05
python -B -X utf8 -m "$m.effects" "$b/common01" fit05
python -B -X utf8 -m "$m.audit" "$b/mix01" mix fit05
python -B -X utf8 -m "$h.assess" hidden "$b/dk01" judge mix01
python -B -X utf8 -m "$m.study" "$b/report01" report mix01 dk01 fit05
python -B -X utf8 -m "$m.study" "$b/view01" viewer report01
python -B -X utf8 -m "$h.progress" "$b/usage01" ledger
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_order.py
~~~

历史 compose01 第一人三次截断后停止，compose02 只继续未派发的其余请求。原始分词前在 initial.json、veto.json 留存初选与二次复核，非自动生成，训练前须已有这两份文件。fit02 是旧后端短批，fit03 是未通过首轮一致性审计的训练，只保留证据，不进入比较。fit04 和 fit05 使用相同的确定性训练实现。前面的 read 只做推理，后端切换仅在反传的训练步骤中生效。train、hold 和验证脚本记录每个样本的原始序号。common01 提供逐次测量与首次实质分叉，mix01 保存匿名映射，report01 覆盖每组全分母，view01 只展示原文及判定。
