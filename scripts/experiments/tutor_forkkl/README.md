# LongTutor 首选词复核与匹配复述条件的自蒸馏

[本次结果](../../../outputs/pa_opsd/tutor_forkkl_20261217_r1/结果.md)　[训练设计](../../../outputs/pa_opsd/tutor_forkkl_20261217_r1/训练.md)　[论文边界](../../../outputs/pa_opsd/tutor_forkkl_20261217_r1/依据.md)

## 变量

1. 重放 tutor_reflect 的 24 份原稿和两个分支的 48 份训练动作。固定学生前缀，用同一冻结父代打分。普通输入、复述原稿、复述通用审稿和复述技能审稿。只保留原词概率、两种建议首个不同位置的建议词概率、首选词及分布距离，未改旧训练记录。
2. 从旧审稿结果取父代失败、建议合格的全部 16 人。固定修订建议，直接复述修订稿的教师目标为 full。对照复述稿来自同起点父代或当前学生，分别记 fixed 与 live。每个学生当前的完整回答可成为本步训练的特权信息。没有更改验证时的任务或加额外回合。
3. 普通父代、复述对照、复述建议三种分布依次记作 P、C、R。以词元位置为单位，计算增量 g=(R−C)正部，回收 d=min(P,(C−R)正部)。新目标为 P−d+sum(d)×g/sum(g)。无有效增加量时回到 P。若 P=C 则在浮点误差内还原 R，若 R=C 则得到 P。每个位置保持合法概率。即使删去共同变化，仍不能保证所转移的内容正确。
4. 学生当前轨迹的完整词表前向 KL，按人和批次依次平均。P、C、R 使用冻结快照，不反向传播。R 和 C 的原始任务、先前助手原稿、末条指令前半句保持不变，只有要复述的正文替换。fixed 与 live 的首步完全相同。训练更新后，学生自己生成下一批对照稿。已有技能只读，没有自动更新技能库。

## 复核命令

仓库根目录用 Python -m 启动。每次运行使用新目录，归档中的实例、上游哈希和样本锁不能直接覆盖。先查本轮实例、密钥授权和计费。下方为归档入口，GPU 通过隐藏 SSH/SCP 执行，评审在本机。用户只需阅读结果，无需重新运行。access 复用 tutor_reflect，需事先放入核对过的 binding.json。训练后适配器随验收回传，远端任务不会自动关机。

```powershell
$l='scripts.experiments.tutor_forkkl'
$f='outputs/pa_opsd/tutor_forkkl_20261217_r1'
python -B -m scripts.experiments.tutor_reflect.access hidden "$f/access01"
python -B -m "$l.ship" hidden "$f/check01" check
python -B -m "$l.plan" "$f/fit01_in"
python -B -m "$l.ship" hidden "$f/fit01" start
python -B -m "$l.audit" "$f/recheck_fit01" fit01
python -B -m "$l.moves" "$f/moves01"
python -B -m "$l.explore" "$f/explore01"
python -B -m "$l.train" "$f/fit02_in" short
python -B -m "$l.ship" hidden "$f/fit02" start
python -B -m "$l.pack" hidden "$f/weights_fit02" fit02
python -B -m "$l.checktrain" "$f/audit_fit02" fit02
python -B -m "$l.train" "$f/fit03_in" train
python -B -m "$l.ship" hidden "$f/fit03" start
python -B -m "$l.pack" hidden "$f/weights_fit03" fit03
python -B -m "$l.checktrain" "$f/audit_fit03" fit03
python -B -m scripts.experiments.tutor_admit.assess hidden "$f/dk01" judge audit_fit03
python -B -m "$l.evaluate" "$f/report01" report audit_fit03 dk01
python -B -m "$l.evaluate" "$f/view01" view report01
python -B -m scripts.experiments.tutor_admit.progress "$f/usage01" ledger
python -B -m pytest -q -p no:cacheprovider tests/test_tutor_forkkl.py
```

pack.py 使用同一父代为字节差分基准。还原命令为 python -B -m scripts.experiments.tutor_forkkl.pack restore <路径/组名.delta.zst> <全新目标文件>，核对 SHA-256 后排他写入。使用相应分支的 adapter_config.json。当前上游需要 tutor_lineage 的 live3 与 tutor_transfer/phase01 中的引擎，非独立发行包。

## 评测界限

48 人 22 道题都是固定训练池。每道题内先平均，再让所有题等权。按题对差值穷举正负号，三项检验一起 Holm 校正。此检验依赖题间独立和零假设下差值符号可交换的近似，历史之间可能重叠。给出题级配对 bootstrap 95% 区间。即时盲核和补充数学复核不替代官方 Content。参与前序研究的人题可能重复。诊断使用现有预测，不训练分类器。单轮对照只验证复述参照更新，不能称为完成跨代继承。

## 补充检查

研究者复核先阅读 audit_fit03/blind.jsonl，按数学复核.md 锁定匿名编号判断到 math_blind.json，再打开分组。主盲审和研究者复核独立留档，sensitivity 为看过两组判定后的事后检查。以下命令从已完成的 fit03、report01 及本次人工记录继续，复跑改用新目录并同步修改输入路径。

```powershell
python -B -m "$l.effects" "$f/effects01" fit03
python -B -m "$l.positions" "$f/positions01"
python -B -m "$l.mathread" "$f/math01" analyze
python -B -m "$l.mathread" "$f/compare01" confirm report01
python -B -m "$l.sensitivity" "$f/sensitivity01"
```

2026-12-17 已完成真实短批、三组训练、回传、逐题附加盲审、数学复核和统计核验。题等权整稿通过率按父代、直接、固定、刷新依次为 26.34%、51.37%、66.08%、39.74%。刷新没通过继承条件。
