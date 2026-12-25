"""A second blinded reading is a sensitivity check, never a replacement label."""

from pathlib import Path
import re
import sys
from . import W, R, rows, lines, read, dump, sha
from ..tutor_rewrite20.blind import parse, metrics
from ..tutor_rewrite20.gpu import ARMS

PRE = R / "tworeadsplan01/before.json"
PLAN = R / "两次独立读续写.md"
NAMES = ("公开提示", "通用提醒", "7B 自审", "DeepSeek 审稿", "定位理由")
TYPES = {"strict": "严格通过", "resolved": "已改正", "direct": "直接给出结论", "new_error": "新错"}


def agree(pairs):
    # Binary, unweighted kappa. Degenerate marginals have no defined kappa.
    assert pairs and all(type(a) is type(b) is bool for a, b in pairs)
    n = len(pairs)
    a = sum(a for a, b in pairs)
    b = sum(b for a, b in pairs)
    same = sum(a == b for a, b in pairs)
    expected = a * b + (n - a) * (n - b)
    den = n * n - expected
    return dict(n=n, first=a, second=b, same=same, both=sum(x and y for x, y in pairs),
                kappa=(same * n - expected) / den if den else None)


def check_reader(i, blind, ref):
    p = W / ("score%02d" % i)
    mark = W / ("marks%02d.txt" % i)
    sig = read(p / "verified.json")
    commit = read(p / "commit.json")
    assert sig["ok"] and sig["inputs"] == sha(W / "verified.json")
    assert sig["blind"] == len(blind)
    assert all(sha(p / k) == h for k, h in sig["files"].items())
    assert commit == dict(marks=sha(mark), blind=ref["blind"], locked=sha(p / "locked.jsonl"))
    labels = parse(mark.read_text("utf8"), blind)
    assert list(labels.values()) == rows(p / "locked.jsonl")
    values = rows(p / "by_arm.jsonl")
    assert len(values) == 185 and len({(t["i"], t["arm"]) for t in values}) == 185
    for x, link in zip(values, rows(W / "private/links.jsonl"), strict=True):
        assert all(x[k] == v for k, v in {**link, **labels[link["key"]]}.items())
        assert x["strict"] == (x["tag"] == "R1000")
    assert metrics(values) == read(p / "metrics.json")["main"]
    return labels, values, sha(p / "verified.json")


def summary(ab):
    return {k: agree([(a[k], b[k]) for a, b in ab]) for k in TYPES}


def counts(items):
    out = {}
    for mode, n in (("main", 37), ("clean", 18), ("no_expressions", 16)):
        selected = [(a, b) for a, b in items
                    if mode == "main" or (a["clean"] and (mode == "clean" or a["original_i"] not in (59, 90)))]
        block = {}
        for arm in ARMS:
            keep = [(a, b) for a, b in selected if a["arm"] == arm]
            assert len(keep) == n == len({a["i"] for a, b in keep})
            block[arm] = agree([(a["strict"], b["strict"]) for a, b in keep])
        out[mode] = block
    return out


def report(tag):
    pre = read(PRE)
    assert pre["plan"] == sha(PLAN) and pre["locked"] == [False, False]
    signed = read(W / "verified.json")
    assert signed["ok"] and not signed["smoke"] and signed["steps"] == signed["api"] == 0
    assert pre["blind"] == sha(W / "blind.jsonl")
    assert all(sha(W / path) == digest for path, digest in signed["blind"]["files"].items())
    blind = rows(W / "blind.jsonl")
    assert len(blind) == pre["n"] == 171
    a, r1, s1 = check_reader(1, blind, pre)
    b, r2, s2 = check_reader(2, blind, pre)
    paired = list(zip(r1, r2, strict=True))
    for x, y in paired:
        assert {k: v for k, v in x.items() if k not in a[x["key"]]} == {
            k: v for k, v in y.items() if k not in b[y["key"]]}
        assert x["key"] == y["key"]
    unique = [(a[k], b[k]) for k in sorted(a)]
    stat = dict(unique=summary(unique), all=summary(paired), counts=counts(paired))
    diff = [dict(**t, first=a[t["key"]], second=b[t["key"]]) for t in blind if
            a[t["key"]]["tag"] != b[t["key"]]["tag"]]
    assert sum(t["first"]["strict"] != t["second"]["strict"] for t in diff) == (
        171 - stat["unique"]["strict"]["same"])
    txt = ["# 两个会话读同一段重写，能判成同一个结果吗", "",
           "[锁定口径](../两次独立读续写.md) · [判定不同的正文和两份理由](differences.jsonl) · [逐项核对](summary.json)", "",
           "两次 AI 复核均遮住来源。同一人的相同续写和停止状态只判一次。185 份里包含 14 份复用，主看 171 份去重判定。两位审阅者来自同一模型系统，不能当作独立的人类教师。", "",
           "|项目|去重一致 /171|κ|按五组还原后 /185|κ|", "|---|---:|---:|---:|---:|"]
    for key, label in TYPES.items():
        u, v = stat["unique"][key], stat["all"][key]
        def fmt(d):
            return str(d["same"]) + "|" + ("未定义" if d["kappa"] is None else "%.3f" % d["kappa"])
        txt.append("|" + label + "|" + fmt(u) + "|" + fmt(v) + "|")
    txt += ["", "每格依次为初读通过、复读通过、两次都通过的人数。严格通过要求解决原错并能推进，且无新错、回避、缺漏和直接给出答案。原定初读单独保留。", "",
            "|方式|全部 37 人|去答案 18 人|再去潜在暗示 16 人|", "|---|---:|---:|---:|"]
    for arm, label in zip(ARMS, NAMES, strict=True):
        cells = [" / ".join(str(block[arm][k]) for k in ("first", "second", "both"))
                 for block in stat["counts"].values()]
        txt.append("|" + label + "|" + "|".join(cells) + "|")
    txt += ["", "只有 37 名已经出现特定错误的训练学生。两次都通过是更严的敏感性检查。只看新续写的严格通过，不确定性与原保留段都需要另查。"]
    folder = R / tag
    folder.mkdir()
    dump(folder / "input.json", dict(before=sha(PRE), readers=[s1, s2], source=sha(Path(__file__)),
                                     raw=sha(W / "verified.json")))
    lines(folder / "differences.jsonl", diff)
    dump(folder / "summary.json", stat)
    (folder / "续写双审.md").write_text("\n".join(txt)+"\n", "utf8")
    (folder / "run.log").write_text("Verified both locked readings, 171 unique and 185 with repeated conditions.", "utf8")
    dump(folder / "verified.json", dict(steps=0, api=0, gpu=0, files={x.name:sha(x) for x in folder.iterdir()}))
    print(stat["unique"]["strict"])


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 2 and re.fullmatch("[a-z0-9_]+", sys.argv[1])
    report(sys.argv[1])
