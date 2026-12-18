# 从 LongTutor 导师错稿检查具体数学操作

[结论](../../../outputs/pa_opsd/tutor_operation_20261216_r1/结果.md) · [审阅](../../../outputs/pa_opsd/tutor_operation_20261216_r1/审阅.md) · [本地逐稿查看](../../../outputs/pa_opsd/tutor_operation_20261216_r1/view01/逐稿核对.html)

在 D:/OPSD 使用现有 Python、numpy、scipy、scikit-learn、tokenizers 和项目已有依赖。依赖已归档的 lesson_rank_20261216_r1/pack01、tutor_peer_20261216_r1/external01、math_content_20261216_r1/panel01 和 holdout.DIRS 所列原始输出、.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json。保留原始数据，不向外部发送。每次新建 outputs/pa_opsd 直接子目录。Windows PowerShell 5.1 读取含中文脚本须使用 UTF-8 BOM，或用 PowerShell 7。

~~~powershell
$dest='outputs/pa_opsd/tutor_operation_local_check02'
$src='scripts/experiments/tutor_operation'
& "$src/rerun.ps1" -Directory $dest
python -X utf8 -m scripts.experiments.tutor_operation.verify outputs/pa_opsd/tutor_operation_20261216_r1/verify02 $dest
python -X utf8 -m scripts.experiments.tutor_operation.view "$dest/view01"
python -X utf8 -m unittest discover -s tests -p test_tutor_operation.py -v
~~~

verify 的第一个参数置于原始归档内，第二个参数是复跑目录。按次使用新的核验目录。

| 模块 | 输出 | 工作内容 |
|---|---|---|
| extract | raw02 | 按题与规范运算去重，保留上下文和字符范围 |
| train short，train | smoke01，fit01 | 真实 CPU 短批与重载，五分组三轮分类器，对照和哈希 |
| evaluate | eval01 | 题内两两排序，按题平均，10,000 次按题重采样。0.5 判冲突，平分算半 |
| induce，holdout | induce01，held01 | 用训练表提炼冲突签名，追加 15 个旧来源，校验公开输入与原文 |
| review | review01 | 合并已锁定的作者数学核算。每条回复最多计一次报警，待定单列 |
| switch | switch01 | 只用首稿和一份备稿作选择。离线复用同文旧分和三题数学标签 |
| verify，view | verify01，view01 | 核对归档和原稿分差，生成本地 HTML |

[作者核算表](../../../data/pa_opsd/tutor_operation_20261216/) 中 learn 和 audit 依次为题号、可用操作、冲突操作、理由，用竖线分隔。其余视为待定。held.txt 首行锁定遮蔽文件哈希，后面每行给出题号及该题下的标签顺序。遇到新输入要重新核算，禁止机械沿用。raw01 已废弃。无新语言模型训练、无 API、无官方重评。
