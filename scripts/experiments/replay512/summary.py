"""Publish the two length conditions and all missing denominators, offline."""

import sys
from . import R, read
from .report import NAMES


def span(s):
    return f"{s['mean']:+.3f} ［{s['ci95'][0]:+.3f}，{s['ci95'][1]:+.3f}］"


def build(dest):
    data = read(dest / "stats.json")
    ledger = data["ledger"]
    g = data["groups"]
    a = data["pairs"]
    assert data["n"] == 700 and all(
        x["prefix"] == 140 and x["new_cap"] == 0 for x in g.values()
    )
    assert sum(x["new"]["old_n"] for x in g.values()) == 700
    n = sum(x["new"]["n_ic"] for x in g.values())
    with (dest / "结果.md").open("x", encoding="utf8") as f:

        def say(*v):
            print(*v, file=f)

        say("# 导师正文从 192 放宽至 512 词元后的同题重测\n")
        say(
            "五组 700 份新回复都自然结束，最长 314 个词元。全部复现旧稿已生成的词元。原先有 186 份写到 192 仍未结束，其中 181 份增加了正文，5 份只补了停止标记。原四维最高的两组名次对调，配对区间仍包含零。\n"
        )
        say(
            "[新旧原文和评分](逐题对照.html)　[逐题数据](scores.jsonl)　[统计、区间与用量](stats.json)　[缺分](missing.jsonl)　[历史清单](../history01/历史首答核对.md)　[配置](../plan.json)\n"
        )
        say("## 逐组结果\n")
        say(
            "训练 0 人，更新 0 步。每组重新前向和评测同一批开发集 140 人，共 92 道当前题。未动封存集。四维为历史利用、策略匹配、连贯和理解各占四分之一，独立 overall 不计入。IC 为教学内容正确性。每组两轮四维均评满 140 人，IC 仅对有分者算均分。\n"
        )
        say(
            "|组别|原未自然结束|新增正文|平均词元，原 / 现|四维，原 / 现|IC，原 / 现|IC 有分，原 / 现|现无内容 / 证据不足 / 请求失败|"
        )
        say("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, name in NAMES.items():
            x = g[k]
            u = x["old"]
            v = x["new"]
            s = v["status"]
            say(
                f"|{name}|{x['old_cap']}|{x['changed']}|{x['old_avg']:.1f} / {x['new_avg']:.1f}|{u['content']:.3f} / {v['content']:.3f}|{u['ic']:.3f} / {v['ic']:.3f}|{u['n_ic']} / {v['n_ic']}|{s.get('no_content', 0)} / {s.get('insufficient', 0)} / {s.get('failed', 0)}|"
            )
        say("\n## 同一权重下的分差\n")
        say(
            "以下用 512 减 192。只比较同一学生、同一题、两次都有分的答复。按当前题号整簇重抽 20,000 次，种子 42，报告 95% 区间。多次探索未作多重比较校正，区间不涵盖不同训练种子的波动。\n"
        )
        say("|组别|四维差与区间|IC 配对数|IC 差与区间|\n|---|---:|---:|---:|")
        for k, name in NAMES.items():
            e = g[k]["effect"]
            say(f"|{name}|{span(e['content'])}|{e['ic']['n']}|{span(e['ic'])}|")
        say("\n## 512 词元下同起点的对照\n")
        say("|前组减后组|四维差与区间|IC 配对数|IC 差与区间|\n|---|---:|---:|---:|")
        for key, e in a.items():
            x, y = key.split("-")
            say(
                f"|{NAMES[x]} 减 {NAMES[y]}|{span(e['content'])}|{e['ic']['n']}|{span(e['ic'])}|"
            )
        say(
            "\n开头加权减同稿纯 CE 的四维差从 +0.030 变为 −0.030。旧回复的截断会改变方法比较，也可能掩盖错误。位置等权组第 23 人、第 3816 题原稿停在“所以这个”，IC 为 5。续写时导师把 3150 ÷ 90 = 35 解释成被减数的变化倍数，IC 降至 2。实际有 10a − a = 3240 − 90，原数为 350。原裁判把尚未写出的 9 倍关系也算进了理由。不能把 IC 当作真实正确率。\n"
        )
        say("## 评测审阅与边界\n")
        say(
            "Codex 沿实际入口自审。五组 Qwen2.5-7B-Instruct NF4 + LoRA 全程冻结，未启动优化器，未计算训练损失或梯度。复用已结束的 128 人续训权重，同稿 CE、开头加权和位置等权从已用过开头加权的联合 42 起步，完整示范与首错纠正从 SFT420 起步。历史示范只作对照，未审核为新的监督材料。五组各自固定原提示、外置预测诊断、策略、贪心解码和原批次。公开历史均早于当前题。前三组第 46、136 人多一条同题历史，保持原输入，故只在各路线内比较方法。固定 128 人均在 420 训练池内，和开发集无学生或当前题号交集。[审计](../audit02/audit.json)\n"
        )
        say(
            "第一轮短批统一每批 4 人，原每批 12 人的两组出现 7 份前缀偏差，整批未送评。按原设置复测，前三组每批 4 人，后两组每批 12 人。36 份技术批和 700 份正式结果均逐词复现。[短批](../short02/verified.json)　[正式](../full02/verified.json)　[零更新](../full02/result/done.json)\n"
        )
        say(
            "本轮是教学正文对照。官方完整 JSON 默认 3000，项目旧正文上限 192，当前正文上限 512。仍保留训练期间的历史采样限制。未重测 3.191 起点，不将其与本轮分数相减。位置等权沿用本次 IC 关联的旧评分 3.207，另一次独立裁判的 3.198 不混入。\n"
        )
        say(
            f"共复用 {data['reused']['content']} 份四维和 {data['reused']['ic']} 份 IC 回执。新 IC 有分 {n}/700。相同正文沿用完整旧回执，变化或原请求失败才重评。新四维使用原版 LongTutor 评分函数，固定提交 ba40af3b9e976f5960c42a15a645c0e9c3a7d718，裁判上限 2500。新 IC 上限 12288。模型 deepseek-v4-flash，温度 0，北邮 https://myai.bupt.edu.cn/llm-gw/v1 。不同轮次评分有随机波动。\n"
        )
        say(
            f"此前 983 次，本次新增 {ledger['total'] - 983} 次，累计 {ledger['total']}/1500。未返回用量的请求不估算词元和费用。\n"
        )
        for k, v in ledger["additional"].items():
            say(
                f"- {k} 请求 {v['calls']} 次，完整 {v['finish'].get('stop', 0)} 次，截断 {v['finish'].get('length', 0)} 次，无回执 {v['finish'].get('no_response', 0)} 次。已收到的用量合计 {v['tokens']['total_tokens']} 词元。"
            )


if __name__ == "__main__":
    build(R / sys.argv[1])
