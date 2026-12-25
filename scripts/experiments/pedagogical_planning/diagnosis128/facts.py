"""Audit fact fields against prior events and original raw outputs, never modify predictions."""

import re, sys, shutil, traceback
from collections import Counter
from .state import data, dt, visible
from .run import ROOT, b
from .control import checked
from ..structure128.score import unique


def inspect(h, reason, raw):
    a = visible(h)["any_tag"]
    match = re.search(
        r"此前至少一个知识标签相同的题答对(\d+)/(\d+)，(距上次答对(\d+)天|同标签题暂无成功记录)",
        reason,
    )
    rate = days = False
    observed = None
    if match:
        n, d = map(int, match.group(1, 2))
        t = None if match[4] is None else int(match[4])
        rate = n == a["correct"] and d == a["n"]
        days = t == a["days"]
        observed = dict(n=d, correct=n, days=t)
    claimed = re.findall(r"曾答对\[(\d+)\]", reason)
    success = {e["q"] for e in h[:-1] if dt(e) < dt(h[-1]) and e["ok"]}
    bad = [q for q in claimed if q not in success]
    loc = [re.search('"' + k + r'"\s*:', raw) for k in ("reason", "diagnosis")]
    return dict(
        reason_first=all(loc) and loc[0].start() < loc[1].start(),
        template=bool(match),
        counts_match=rate,
        days_match=days,
        both=days and rate,
        cites=bool(claimed),
        supported_cites=bool(claimed) and not bad,
        bad_cites=bool(bad),
        observed=observed,
        expected=a,
        claims=claimed,
        bad=bad,
    )


def run(out, tag):
    src = ROOT / tag
    checked(src)
    pred = unique(src / "result/pred.jsonl")
    ids, meta, hist = data()
    assert set(pred) == set(ids["dev"])
    raw = {v["key"]: v["text"] for v in b.rows(src / "result/raw.jsonl")}
    assert set(raw) == set(pred)
    total = Counter()
    with (out / "audit.jsonl").open("x", encoding="utf8") as f:
        for k in ids["dev"]:
            x = pred[k]
            valid = bool(x["diagnosis"])
            r = inspect(hist[k], x["reason"] if valid else "", raw[k] if valid else "")
            r["valid"] = valid
            correct = x["diagnosis"] == meta[k]["diagnosis"]
            r["facts_and_diagnosis"] = r["both"] and correct
            total.update({name: int(v) for name, v in r.items() if isinstance(v, bool)})
            b.line(f, dict(i=meta[k]["i"], key=k, q=meta[k]["q"], correct=correct, **r))
    b.save(out / "counts.json", dict(n=len(pred), source=tag, **total))
    print(total)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        run(out, sys.argv[2])
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
