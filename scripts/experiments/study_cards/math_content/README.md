# 同人同题的数学步骤与旧题引用

[结果与限制](../../../../outputs/pa_opsd/math_content_20261216_r1/结果.md)。固定八组旧模型、140 人开发输入，既定 36 人的全部 288 份回答。只读核对，不运行模型和裁判。

从 D:/OPSD 运行，Python 环境含 numpy、tokenizers、playwright 和本机 Chrome。输出必须是新目录。Windows 下用隐藏进程分别运行下列模块并保存标准输出、错误输出及退出状态。令 X 为包含原始预案和 blind01 的可核验副本，保持原始依赖路径。blind.py 只负责遮蔽和随机排列，不自动赋予数学标签。既有盲审输入和逐条判定文件锁定在原运行中，复算时直接复用。重做盲审需独立锁定新的标签摘要。

```powershell
$k='scripts.experiments.study_cards.math_content'
$src='outputs/pa_opsd/math_content_20261216_r1'
$x='outputs/pa_opsd/math_content_replay_NEW'
New-Item -ItemType Directory $x
Copy-Item "$src/blind01" "$x/blind01" -Recurse
python -X utf8 -m "$k.panel" $x "$x/panel01"
python -X utf8 -m "$k.compare" "$x/panel01" "$x/stats01"
python -X utf8 -m "$k.audit" $x "$x/audit02"
python -X utf8 -m "$k.exact_refs" $x "$x/exact02"
python -X utf8 -m "$k.figure" "$x/stats01" "$x/figure01"
python -X utf8 -m "$k.view" $x "$x/view01"
```

输入来自 lesson_rank 的 pack01、相应六组生成回执、order_consistency 原卡两组以及既有数学判定。panel.py 校验输入、模型输出绑定和协议。compare.py 生成同人均差界限与按题整簇区间，audit.py 独立以权重核算。exact_refs.py 另匹配同序同次数成功异题。figure.py 绘图，view.py 验证离线 HTML 288 份逐字切换。audit01 与 exact01 为整理源码前留档，引用后缀 02 的复算。

训练来源另用 python -X utf8 -m "$k.source_check" "$x/source03"。只从原联合 42 训练清单取当前题号。重建实际输入，检查元数据原文和纯数值等式。[覆盖面和局限](../../../../outputs/pa_opsd/math_content_20261216_r1/来源核对.md)。回归见 tests/test_citation_alias_math.py。
