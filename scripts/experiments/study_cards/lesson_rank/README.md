# 学生草稿选稿与历史引用核对

[结果](../../../../outputs/pa_opsd/lesson_rank_20261216_r1/结果.md) · [审阅](../../../../outputs/pa_opsd/lesson_rank_20261216_r1/审阅.md) · [逐人对照](../../../../outputs/pa_opsd/lesson_rank_20261216_r1/view02/逐人对照.html)。2026 年 12 月 16 日。CPU 已跑完。未替换写作主入口，改号输入未推理。

## 选稿接口

仓库根目录用本机 Python。设置 PYTHONPATH 包含仓库根及 .codex_tmp/diagnosis_probe_deps，使用项目的 tokenizers、NumPy 和 SciPy。每行 JSON 含 public 两条公开对话与 texts 字符串列表，可选 id。输出 choices.jsonl 的 selection 索引从零开始，content 为主选择。调用普通接口不需要训练或评分文件。

```powershell
$m = 'scripts.experiments.study_cards.lesson_rank'
$n = 'outputs/pa_opsd/lesson_rank_20261216_r1'
python -X utf8 -m "$m.select" "$n/pack01/public.jsonl" "$n/fit01/model.json" NEW_DIRECTORY
```

## 全流程复算

使用新目录，以下给出模块与参数。Windows 实际批处理使用 Start-Process -WindowStyle Hidden，逐步检查退出码，标准输出和错误分开保存。固定 PYTHONHASHSEED=0，BLAS 与 OMP 单线程。所有运行只读本地已核验归档，保持原目录结构及 .codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json。每一行在仓库根用 python -X utf8 -m scripts.experiments.study_cards.lesson_rank. 加模块名启动。将 RUN 替换为已经创建的空根目录。

```text
pack RUN/pack01
fit RUN/pack01 RUN/smoke01 --smoke
fit RUN/pack01 RUN/fit01
select RUN/pack01/public.jsonl RUN/fit01/model.json RUN/freeze01 --study
evaluate RUN RUN/freeze01 RUN/stats02
audit RUN RUN/audit02
neighbor RUN RUN/neighbor01
seeds RUN/neighbor01 RUN/seeds02
select RUN/pack01/public.jsonl RUN/fit01/model.json RUN/replay01
view RUN RUN/view02
```

pack.py 指定六个训练草稿来源和六个开发候选来源。study 按归档顺序重算两个 314 候选的对照。evaluate 只读六组 Content 回执，写出逐人结果和 92 题整簇区间，保留缺失。audit 复核原始完整历史。neighbor 核对另外六个适配器，生成只改当前题号的实验输入。seeds 配对 42、314、2718，同一学生的三次结果一起抽样。view 产出可离线筛选的 HTML。测试命令为 python -X utf8 -m unittest discover -s tests -p test_lesson_rank.py -v。
