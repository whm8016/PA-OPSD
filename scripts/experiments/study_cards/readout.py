"""Render short cards and freeze a deliberately weak diagnostic clue before unmasking."""

import argparse
import json
from pathlib import Path

from scripts.experiments.study_cards.pilot import PARTS, TARGETS, digest, save


def readout(out):
    lock = json.loads((out / "lock.json").read_text(encoding="utf-8"))
    if (digest(out / "cards.json") != lock["cards"] or (out / "revealed.json").exists()
            or (out / "readout_lock.json").exists()):
        raise ValueError("Requires frozen, unrevealed cards")
    cards = json.loads((out / "cards.json").read_text(encoding="utf-8"))
    decisions = []
    lines = ["# 两道带余除法题的 24 张学情卡", "",
             "训练集探索。先从题干审阅题型，再从严格早于当前题的记录中取证。位置编号按学生原始历史。", ""]
    for c in cards:
        qid = c["qid"]
        records = c["records"]
        same = [r for r in records if r["family"] == TARGETS[qid]]
        success = [r for r in same if r["right"] and r["days"] <= 1]
        # Ordering of different records with identical timestamps is unknown.
        recent_match = bool(success) and all(r["right"] for r in same if r["days"] <= success[0]["days"])
        clue = "近期同型成功" if recent_match else "未见近期同型成功或有相抵记录"
        cited = []
        for group in [same, *[[r for r in records if r["family"] == p] for p in PARTS[qid]], records]:
            for record in group:
                if record not in cited:
                    cited.append(record)
                    break
        cited = cited[:3]
        if recent_match:
            question = ("你先选哪个除数？它为什么已经是最小的？" if qid == "1121" else
                        "这次给的是四个数的和。你会先从总和里减去哪两个数？")
        else:
            question = ("余数是 14，除数能等于 14 吗？说说理由。" if qid == "1121" else
                        "先看第一问：已知的商和余数在四个数的总和里吗？")
        uid = c["id"].split("||")[0]
        lines += [f"## 题 {qid} · 学生 {uid}", "", c["current"].split("知识点:")[0].strip(), "",
                  f"严格在先 {c['prior_n']} 条，匹配已审题型 {len(records)} 条。{clue}。", ""]
        for r in cited:
            lines.append(f"- 历史 #{r['pos']}，题 {r['qid']}（{r['family']}），提前 {r['days']*1440:.1f} 分钟，"
                         + ("答对" if r["right"] else "答错") + "。")
        if not cited:
            lines.append("本题型目录没有检索到关联记录。")
        missing = [part for part in PARTS[qid] if not any(r["right"] and r["family"] == part for r in records)]
        lines += ["", "缺口：" + ("缺少答对记录的分项：" + "、".join(missing) + "。" if missing else "")
                  + "缺少当前题的具体作答步骤。", "示范首问（尚未经教学评分）：" + question, ""]
        decisions.append({"id": c["id"], "qid": qid, "positions": [r["pos"] for r in cited],
                          "recent_same_success": recent_match, "question": question})
    (out / "学情卡.md").write_text("\n".join(lines), encoding="utf-8")
    save(out / "blind_readout.json", decisions)
    hashes = {name: digest(out / name) for name in ("学情卡.md", "blind_readout.json")}
    save(out / "readout_lock.json", dict(hashes, script=digest(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    readout(parser.parse_args().out)
