"""Find simple calendar-day queries for a reference-consistency audit. No correction."""

import re
import shutil
import sys
import traceback
from collections import Counter
from datetime import date
from pathlib import Path

from .features import dates, unpack
from .run import lines, sha, source, src, truth, write


def check(out):
    write(
        out / "config.json",
        {"api": 0, "source": sha(src / "manifest.json"), "exploratory": True},
    )
    result = []
    for name in ("sft_memory_first", "stage2", "dev_prompts"):
        prompt = list(source(name))
        ref = list(source("dev_references")) if name == "dev_prompts" else prompt
        for r, t in zip(prompt, ref, strict=True):
            assert r["sample_id"] == t["sample_id"]
            q = r["messages"][1]["content"].split("- Q2: ")[-1].split("\n")[0]
            if len(dates.findall(q)) != 1 or not re.search("多少|几道|几次|几个", q):
                continue
            if re.search(
                r"包含|涉及|有关|关于|相关|知识|题型|各|几天|从|到|期间|前|后|上午|下午|时|点|分钟|错误率|正确率|比例|分别|\[|去重|不同|连续|填空|单选|[“‘]|模块|其中|:|哪几",
                q,
            ):
                continue
            day = date(*map(int, dates.findall(q)[0]))
            h, c, qs = unpack(r["messages"][1]["content"])
            assert q == qs[1]
            gold = truth(t)[1][1]
            want = (
                "正确" if re.search("正确|答对", q) else "错误" if "错误" in q else None
            )
            facts = [
                {
                    "pos": i + 1,
                    "id": v["qid"],
                    "time": v["date"].isoformat(),
                    "status": v["result"],
                }
                for i, v in enumerate(h + [c])
                if v["date"].date() == day and (not want or v["result"] == want)
            ]
            current = c["date"].isoformat()
            counts = {
                "strict": sum(v["time"] < current for v in facts),
                "prefix": sum(v["pos"] <= 199 for v in facts),
                "with_current": len(facts),
            }
            result.append(
                {
                    "id": r["sample_id"],
                    "split": name,
                    "qid": c["qid"],
                    "q": q,
                    "ref": gold,
                    "cutoff": current,
                    "counts": counts,
                    "facts": facts,
                }
            )
    lines(out / "facts.jsonl", result)
    write(out / "coverage.json", Counter(r["split"] for r in result))
    for r in result:
        print(r["split"], r["qid"], list(r["counts"].values()), r["ref"][:95])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out)
    try:
        check(out)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
