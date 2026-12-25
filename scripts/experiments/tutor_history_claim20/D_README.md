# D 开发集历史断言复核

仅重读公开首答和本人的严格早期历史。项目根目录运行，使用本地 CPU。原 24 人见 PLAN.md，互补 116 人见 D_PLAN.md 和 HOLD_PLAN.md。全部文件在 `outputs/pa_opsd/tutor_history_claim20_20261220_r1/`。无额外模型更新、推理、裁判或联网。

## 复验已锁结果

```powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_verify dscore01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_score dscore_check01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_narrow dscore_check01 dnarrow_check01
```

第一条只读，按原证据核对逐句引文和全部分母，用每道题的被抽次数独立复算配对区间。后两条各写新目录，再次执行须换名。d_score 先核对 116 人整组标签和哈希，再开封核对来源、逐人 token、文本、旧题和同刻。旧 24 人使用原始锁定标签和细分表，独立的普通称赞、无旧编号史和仅指当前题补记在 dmarks01/prior24.json。full 140 人以面板编号和个人序号共同配对，再按当前题号聚类。不能将两个面板中相同序号当作同一人。

## 原始流程

```powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_deal ddeck01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_lock ddeck01 dmarks01 bfb73de9a471dc1835a3d4e00be9f4ff9b174ef0d2c91fddd0f15630d48e6b0f
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_score dscore01
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_narrow dscore01 dnarrow01
```

这几条用于说明现有封存输入的产生过程，已执行的标签不可重建覆盖。d_deal 乱序使用新的随机盐，重做时不能将既有编号套到新顺序。d_lock 前按盲号每批最多 12 份保存 b01.tsv 等，字段依次为编号、主类和标志、证据题号、逐字引文、判读理由。复查改判保留在 corrections.json。d_lock 将输入指纹和逐件标记一起封存。只有全部锁定才可打开 private 中的回映表。dscore01 保存完整逐人依据和聚合结果。dnarrow01 是锁定后追加的口径敏感性分析，原宽 R 中只取文字直接说明做对的句子，另将其与已锁 Q、再去掉边界 Q 的集合分别合并。

brief 已按既定 24 人流程追加 deck05 和 score05。互补人群另使用 `d_deal ddeck02 ddeck01` 保留同人同文标签，116 人中有 114 篇新增。其余复核步骤如下。d_verify 单独运行可只读验收。d_lock 已归档，不重复执行。d_score、d_narrow、d_report 输出名必须换新才能重跑，d_report 仅从通过核验的正式 dscore02 与 dnarrow02 取数。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_lock ddeck02 dmarks02 a4866de835a900c4b0c9153a57ae9ee89a4c5d080136cb07e3196cfbc1994e7a
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_score dscore02 72d4fb0eb5be80015fe5e6a27de147b85448fe030143a665adb01af131d012d7
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_verify dscore02
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_narrow dscore02 dnarrow02
python -B -X utf8 -m scripts.experiments.tutor_history_claim20.d_report dreport02
```

最终中文说明见输出根目录的 `D历史断言_三组140人.md` 和 `七组文字题历史断言.md`。dreport02 同时校验早先两组数字未变，保留 140 人的逐句证据、分层配对差、分题影响和事后同号子组。所有旧回复按官方部署输入核对，历史判读本身仅用于研发排查。

## 限制

每份只计一次，当事学生只有整题正误，没有中间运算。公开卡中的真实旧号仍可能搭配错误题意。父题错但某一步是否正确没有直接证据，除非明确把整题说对或题面本身可证伪，不计硬冲突。将图像占位无法分辨的形状、类比过满与明确事实错误分开。所有结果均为同一开发集的人工排查，原 24 人已被查看，116 人只能作为分列的补查。
