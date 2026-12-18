# 学生在线前文中的旧题选择

2026-12-16，7B 双视图定点换序。[入口与命令](../../../../outputs/pa_opsd/citation_swap_20261216_r2/README.md) · [训练审阅](../../../../outputs/pa_opsd/citation_swap_20261216_r2/审阅.md) · [原卡 Content 和双序引用结果](../../../../outputs/pa_opsd/citation_swap_20261216_r2/结果.md)。仅在训练中改变第二视图的两条记录。

[结果与审阅](../../../../outputs/pa_opsd/citation_prefix_20261216_r2/结果.md) · [第一版限制](../../../../outputs/pa_opsd/citation_prefix_20261216_r1/结果.md) · [新版预案](../../../../outputs/pa_opsd/citation_prefix_20261216_r2/预案.md)

只用公开卡片、严格在先的作答和学生在线生成的前文决定是否监督。模型仍自由写作。部署没有参考、强制编号或预填的回复。固定旧题检索、预测诊断与策略。该入口针对原卡 Content，未训练诊断或 Memory。

## 离线复算

在项目根目录使用已有训练环境。每次改用新输出目录。prepare 读取原 420 人训练面板、原始历史与三组存档，按唯一编号和知识点生成候选。trace 逐词元核对首次可区分正误的分支和完整编号，生成修正前的覆盖。guard_audit 检查新版实际启用的子集和被排除的答对记录。原输入与分词器见 [manifest](../../../../outputs/pa_opsd/citation_prefix_20261216_r2/prepare02/manifest.json)。默认需项目原分词器和已核验的训练归档。

```powershell
$mod = "scripts.experiments.study_cards.citation_prefix"
$out = "outputs/pa_opsd/citation_prefix_replay_" + (Get-Date -Format yyyyMMdd_HHmmss)
New-Item -ItemType Directory -Path $out
python -X utf8 -m "$mod.prepare" "$out/prepare"
python -X utf8 -m "$mod.trace" "$out/prepare" "$out/trace"
python -X utf8 -m "$mod.guard_audit" "$out/trace" "$out/guard"
python -X utf8 -m "$mod.local" "$out/prepare" "$out/local"
python -X utf8 -m "$mod.readout" "$out/local" "$out/trace" "$out/readout"
python -X utf8 -m "$mod.review" "$out/trace" "$out/review"
python -X utf8 -m pytest -q tests/test_citation_prefix_guard.py tests/test_citation_prefix.py tests/test_evidence_choice.py tests/test_next_step.py
```

local 在随机小模型上用旧 7B 的首批轨迹作一步真实更新。readout 比较同一批旧前文的分支对数比，保持第一版 307 条读出以便复算。review 导出第一版 140 人逐例核对。association、sensitivity 复核旧稿与已有评分的关系，用第一版定位，不作新评分。先把 r1 的《关联预案.md》原样复制到本次目录。

```powershell
Copy-Item outputs/pa_opsd/citation_prefix_20261216_r1/关联预案.md "$out/关联预案.md"
python -X utf8 -m "$mod.association" "$out/trace" "$out/assoc"
python -X utf8 -m "$mod.sensitivity" "$out/assoc" "$out/controls"
```

## 7B 入口与状态

当前包在 [r2](../../../../outputs/pa_opsd/citation_prefix_20261216_r2/bundle.json)。r1 已停用，原代码在 r1/frozen。r2 的 prepare02 是回退前的候选，训练与逐题验证均调用 run.protected_choices。guard01 是过滤后的实际覆盖回放。run.step 的 replay 只接受 CPU。正式在线采样不能传入 replay。

在已核对的北邮实例上，先验证归档、环境、公钥、显存、后台队列和隐藏运行方式。由 r2 的 hidden.py 调用 transfer.py、window.py、watch.py，分别在新日志下执行检查、上传、窗口测试、单阶段启动、回传和核验。已归档端口仅指历史实例。切换实例须重新核对地址、公钥、端口和设备身份。服务器调用形式如下。

```bash
bash run.sh teacher smoke
bash run.sh evidence smoke
# 两组短批均回传并经 verify.py、audit.py、proof.py 通过后，依次启动并逐组复核。
bash run.sh teacher formal
bash run.sh evidence formal
```

每组 smoke 4 人 1 步和 4 份开发生成。formal 从固定 SFT 父代重新开始，420 人 105 步和 140 份开发生成。远端配置及输出含 config、rollouts、steps、adapter、generate/responses、receipt。参见 [训练入口](run.py) 和 [损失](branch.py)。本地小模型和包内加载通过。已完成 [7B 真机验证和正式训练](../../../../outputs/pa_opsd/citation_prefix_20261216_r2/正式审阅.md)。以下为已归档的复算命令，每次输出改用新目录，并先检查所需的上游文件。评分与复核只读本轮旧回执，不重复发送请求。

## 正式分析

```powershell
$mod = "scripts.experiments.study_cards.citation_prefix"
$p = "outputs/pa_opsd/citation_prefix_20261216_r2"
python -X utf8 -m "$mod.effects" generated $p "$p/generated02"
python -X utf8 -m "$mod.effects" scores $p "$p/scores02"
python -X utf8 -m "$mod.supplement" order $p "$p/order02"
python -X utf8 -m "$mod.rank_audit" $p "$p/rank02"
python -X utf8 -m "$mod.supplement" split $p "$p/split02"
python -X utf8 -m "$mod.viewer" $p "$p/view02"
```

effects 读取正式两组和旧联合 42 的训练、部署及零更新记录。generated 核对原卡自由生成，scores 将固定前文逐节点读数合成完整题号加右括号概率。需先用 tree 构建输入，在原实例上由 tree_access.py 验证两套权重、四人零更新前向及全 95 人，不能用贪心文本替换概率。supplement 与 viewer 读已冻结的 01 版上游。rank_audit 逐人核对训练提示及候选次序。math_review 采用固定 36 人面板，先混排，再凭留档的标签与散列回填。plan_models、grade_models、evaluate_models 和 recheck_models 保存在实验目录。两组各 140 份新正式回复的语义调用授权仅限本轮，不能因复现再次调用。后两脚本读当轮回执并独占创建 model_stats01 和 recheck.json。再次运行应在保留上游绑定的独立副本，不覆盖历史结果。

## 训练侧的换位对照

```powershell
$b = "outputs/pa_opsd/citation_swap_20261216_r1"
python -X utf8 -m "$mod.paired_swap" $p "$b/audit02"
python -X utf8 -m "$mod.swap_local" $p "$b/audit02" "$b/local02"
python -X utf8 -m pytest -q tests -k citation_prefix
```

[方法和审阅](../../../../outputs/pa_opsd/citation_swap_20261216_r1/结果.md)。按 420 人两套训练轨迹调整第二视图，只换两条记录。第二个入口只做本地随机小模型真实一步，固定历史首批，无 7B 训练或裁判调用。
