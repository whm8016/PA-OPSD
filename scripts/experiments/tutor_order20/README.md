# O 路　调换顺序，复核删错题题干的作用

[P 路输入和指标](../tutor_prune20/README.md) · [P 路静态核查](../../../outputs/pa_opsd/tutor_prune20_20261220_r1/tests01/checks.json) · [O 路归档](../../../outputs/pa_opsd/tutor_order20_20261220_r1/)

## 为什么还要倒序

93 人能做删同样条数的比较。原卡按正误排列，93 人被删的错题平均位置都靠后。错题平均在第 2.69 条，答对题平均在第 1.22 条。如果同一模型偏向首条，单看原序就难以分清题干和位置的影响。

本组沿用 P 路刚选出的题号，只把教师可引用历史的整条列表倒过来。教师备注、数学提示和示范保留原文。public 学生原卡始终正序。教师条件沿用 joint 全部正文、select 优先一条、W 删全部错题正文、Wm 删配对错题正文、Rm 删配对答对题正文。每条记录的时间、题号和正误仍跟在一起。先按 P 的原卡配对，再把同一批题反转，避免重新选题。逐人断言倒序能还原原输入。测过本批 128 人的所有条件，倒序前后的分词长度逐条相同。

沿用固定训练池 128 人、57 个题号、53 个题干簇、冻结 420 人 SFT。技术短批仅前 4 人验收，共 29 次前向。正式探针 128 人，共 1,037 次前向。训练 0 人，开发评测 0 人，不用封存集或裁判 API。GPU 程序按哈希复用 [D 路零更新入口](../../../outputs/pa_opsd/tutor_harness20_20261220_r1/probe01/payload/gpu.py)。原始学生词元序列和每个数学半句不变，学生与教师都不反传。局部概率用于判断机制。

## 如何合并

先取每个人 Wm 减 Rm 的差，再对同一人的原序和倒序取均值。比较的是首个方括号题号从起点到首次错误分叉的合法数字概率。没有分叉可测的情况按 P 规则处理，35 人无编号、1 人无成功候选均保留在 128 人中，配对差计零。另报 92 人有可测数字、93 人实际配对及 70 人二者皆有的结果。15 份首引卡内错题和 13 份卡外题的第一次分叉另报。数学半句、原稿数学片段独立报告。

结果 `order.average.Wm_vs_Rm.all.mean.digit` 是每人两序平均后，先在同题内平均，再取 57 题均值。另报 `person_mean`。两种不确定性均按 53 个题干簇重抽 5,000 次，种子 42。同一题的两种顺序一起抽，不增加样本量。`order.interaction` 取倒序差减原序差。若倒序后作用反向，需要特别注意固定位置偏好。O 不改动 P 单独以原卡顺序计算的预设比较。

两序平均使每条记录的平均位置落在卡片中央。三条记录的中间位仍是中间位，首尾位置也可能受不对称影响。配对时刻的绝对差按人中位数约 34.76 天。31 人在各自的配对中，平均绝对时差不超过 24 小时，另列作敏感性分析。该条件不保证同一自然日。不同旧题之间的表述长度、题型和关系仍会不同。不能把所有差值归因于正误本身。

## 复现

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_tutor_order20.py -v
python -B -X utf8 -m scripts.experiments.tutor_order20 prepare probe_smoke01 probe smoke
# 统一调度器发送 payload，在实例执行 python -B -u gpu.py <model> <parent>，回传 return.tar 与 returned.json
python -B -X utf8 -m scripts.experiments.tutor_order20 verify probe_smoke01
python -B -X utf8 -m scripts.experiments.tutor_order20 prepare probe01 probe full
# 同样收发
python -B -X utf8 -m scripts.experiments.tutor_order20 verify probe01
# 参数依次为新合并目录、P 的已核验完整阶段、O 的已核验完整阶段
python -B -X utf8 -m scripts.experiments.tutor_order20 combine combine01 probe01 probe01
```

每次复跑使用新目录。独立阶段存档同 P 路。O 单组回传核验公共输入 128 人和单条历史 26 人的 joint 和 select，共 180 条与 D 逐词一致。合并时从两边签收的原始分数复算，再校验所有题目和处理一致。合并输出包括 plan.json、average.jsonl、interaction.jsonl、paired.json 和 verified.json。两个阶段的原始文件只读。
