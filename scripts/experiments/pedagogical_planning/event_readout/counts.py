"""Descriptive only. Keep all queries, isolate explicit single counts and flag unknown format."""

import re
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path

from .run import lines, read, sha, write


def wanted(text):
    return len(re.findall(r"多少|几次|几道|几个", text)) == 1 and not re.search(
        r"分别|题号|编号|ID|哪些|列出|正确率|比例|列举|准确率|其中|哪几|题目号|并|不同|几天|统计特征|几小时|几分钟|差值|几种|多少天|多少个知识点|百分|平均|时间差|几月|第几",
        text,
        re.IGNORECASE,
    )


def take(s):
    m = re.match(
        r"^(?:共(?:有)?|总共(?:有)?|一共(?:有)?|总计|合计|共有)?\s*(\d+)(?:道|次|题|个|条|[\s，,。；;（(]|$)",
        s.strip(),
    )
    return int(m[1]) if m else None


def run(out, p):
    stress = p / "stress01/interventions.jsonl"
    paired = p / "audit01/paired.jsonl"
    write(
        out / "config.json",
        {
            "inputs": {str(q): sha(q) for q in (stress, paired)},
            "api": 0,
            "posthoc": True,
        },
    )
    results = []
    for r, a in zip(read(paired), read(stress), strict=True):
        assert r["id"] == a["id"]
        q = r["qs"][1]
        g = r["ref"][1]
        target = take(g)
        preds = {k: take(v[1]["answer"]) for k, v in r["memory"].items()}
        supported = wanted(q) and target is not None
        result = {
            "id": r["id"],
            "split": r["split"],
            "query": q,
            "reference": g,
            "target": target,
            "supported": supported,
            "wanted": wanted(q),
            "given": preds,
            "match": {k: supported and v == target for k, v in preds.items()},
        }
        for tag in ["count", "count_flip"]:
            e = a["probe"][tag]
            result[tag] = take(e["structured"]["answer"]) == int(e["gold"])
            result[tag + "_mode"] = e["structured"]["mode"]
        results.append(result)
    lines(out / "paired.jsonl", results)
    summary = {}
    for split in ["stage2", "dev"]:
        sub = [r for r in results if r["split"] == split]
        summary[split] = {
            "n": len(sub),
            "queries": sum(r["wanted"] for r in sub),
            "reference_readable": sum(r["supported"] for r in sub),
            "matches": {k: sum(r["match"][k] for r in sub) for k in sub[0]["match"]},
            "synthetic_pair": sum(r["count"] and r["count_flip"] for r in sub),
            "synthetic_mode": Counter(r["count_mode"] for r in sub),
        }
    write(out / "metrics.json", summary)
    print(summary)


if __name__ == "__main__":
    out, p = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out)
    try:
        run(out, p)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
