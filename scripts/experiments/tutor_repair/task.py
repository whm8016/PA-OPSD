"""Only the public LongTutor messages. The same records in two natural presentations."""

from pathlib import Path
import re, hashlib, json

H = "可引用历史"
REF = re.compile(r"\[(\d+)\]")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    with Path(p).open("x", encoding="utf8") as f:
        json.dump(x, f, ensure_ascii=False, indent=1, allow_nan=False)


def read(p):
    return json.loads(Path(p).read_text("utf8"))


def rows(p):
    with Path(p).open(encoding="utf8") as f:
        return [json.loads(l) for l in f]


def add(p, x):
    with Path(p).open("a", encoding="utf8") as f:
        print(json.dumps(x, ensure_ascii=False, allow_nan=False), file=f)


def q(t):
    return REF.match(t)[1]


def date(t):
    return t.rsplit("时间: ", 1)[1].splitlines()[0]


def split(r):
    top, bottom = r["public"][1]["content"].split("\n学情记录\n")
    card, tail = bottom.split("\n预测诊断：")
    return top.removeprefix("当前题\n"), json.loads(card), tail


def change(r, h):
    cur, card, tail = split(r)
    assert sorted(card[H]) == sorted(h)
    content = (
        "当前题\n"
        + cur
        + "\n学情记录\n"
        + json.dumps({**card, H: h}, ensure_ascii=False)
        + "\n预测诊断："
        + tail
    )
    return dict(r, public=[r["public"][0], dict(r["public"][1], content=content)])


def facts(r):
    cur, card, _ = split(r)
    h = card[H]
    assert all(
        date(t) < date(cur) and t.endswith(("结果: 正确", "结果: 错误")) for t in h
    )
    right = {q(t) for t in h if t.endswith("结果: 正确")} - {q(cur)}
    bad = {q(t) for t in h if t.endswith("结果: 错误")} - {q(cur)}
    return q(cur), right - bad, bad - right


def status(r, content):
    current, good, bad = facts(r)
    cites = [i for i in REF.findall(content) if i != current]
    visible = {q(t) for t in split(r)[1][H]}
    return dict(
        first=cites[0] if cites else None,
        refs=cites,
        good=sorted(good),
        eligible=bool(good),
        hit=bool(cites and cites[0] in good),
        safe=bool(cites and set(cites) <= good),
        outside=bool(set(cites) - visible),
        conflict=bool(set(cites) & (visible - good - bad)),
        wrong=bool(set(cites) & bad),
        silent=not cites,
    )


def rank(pair, response):
    """A donor must be a visible, unambiguous successful problem that the model cited."""
    a, b = [status(view, text) for view, text in zip(pair, response, strict=True)]
    assert a["good"] == b["good"]
    if not (a["hit"] or b["hit"]):
        return None
    valid = [u["first"] for u in (a, b) if u["hit"]]
    # Break ties using the first success in the source retriever's rank.
    target = next(q(t) for t in split(pair[0])[1][H] if q(t) in valid)
    return dict(
        target=target,
        priority=2 if len(valid) == 1 else int(a["first"] != b["first"]),
        answers=[a["first"], b["first"]],
    )
