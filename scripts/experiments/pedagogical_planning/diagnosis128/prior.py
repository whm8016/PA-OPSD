"""Train the model to generate an independently derived reason before Diagnosis."""

import sys, json, shutil, traceback, csv, os
from pathlib import Path
from .run import ROOT, b, HERE, D, remote, panel
from .state import data, visible, dt, TABLE


def fact(h, item, r, pairs):
    f = visible(h)
    a = f["any_tag"]
    q = f["current"]
    assert item["核查"] == "本轮核对相符" and item["题号"] == q == r["current"]
    assert r["cutoff"] == f["cutoff"] and item["关键推理"]
    gap = "同标签题暂无成功记录" if a["days"] is None else f"距上次答对{a['days']}天"
    msg = (
        f"此前至少一个知识标签相同的题答对{a['correct']}/{a['n']}，{gap}。本题关键是"
        + item["关键推理"].rstrip("。")
        + "。"
    )
    candidates = {}
    pri = {"同构": 3, "变式": 2, "步骤": 1}
    for e in h[:-1]:
        old = e["q"]
        if (
            old == q
            or not e["ok"]
            or dt(e) >= dt(h[-1])
            or old not in r["eligible"] + r["steps"]
        ):
            continue
        link = pairs[q, old]
        if link["kind"] not in pri or not link["shared"] or not link["delta"]:
            continue
        candidates[old] = (pri[link["kind"]], dt(e), old)
    old = None
    if candidates:
        _, _, old = max(candidates.values())
        link = pairs[q, old]
        scope = {"同构": "解法相同", "变式": "需要调整", "步骤": "仅共用局部步骤"}[
            link["kind"]
        ]
        msg += (
            f"曾答对[{old}]，{scope}。"
            + link["shared"].rstrip("。")
            + "。"
            + link["delta"].rstrip("。")
            + "。"
        )
    assert not any(l in msg for l in b.LABELS)
    return msg, old


def reorder(tok, r, reason):
    obj = json.loads(tok.decode(r["tokens"]))
    obj["reason"] = reason
    seq = ["memory", "reason", "diagnosis", "strategy", "content"]
    text = json.dumps({k: obj[k] for k in seq}, ensure_ascii=False)
    assert json.loads(text) == obj
    parts = []
    end = 0
    for k, v in [(f"Q{j + 1}", x["answer"]) for j, x in enumerate(obj["memory"])] + [
        (k, obj[k]) for k in seq[1:]
    ]:
        s = json.dumps(v, ensure_ascii=False)
        t = text.index(s, end) + 1
        parts.extend([(None, text[end:t], 0), (k, s[1:-1], r["weights"][k])])
        end = t + len(s) - 2
    parts.append((None, text[end:], 0))
    new = b.ex(tok, r["i"], "official", r["prompt"], parts)
    for k in r["fields"]:
        assert abs(new["weights"][k] - r["weights"][k]) < 1e-12
        if k not in ("format", "reason"):

            def words(z):
                return [
                    u
                    for u, v in zip(z["tokens"], z["mask"], strict=True)
                    if z["fields"][v] == k
                ]

            assert words(new) == words(r)
    assert new["mask"].index(new["fields"].index("reason")) < new["mask"].index(
        new["fields"].index("diagnosis")
    )
    return new


def prepare(out, mode):
    assert mode in ("short", "full", "local")
    ids, tr, starts = panel()
    keys, meta, hist = data()
    assert (
        ids == keys
        and b.sha(b.MATH) == b.load(D / "verified.json")["sources"][str(b.MATH)]
    )
    tok = b.Tokenizer.from_file(str(b.TOK))
    items = {r["题号"]: r for r in csv.DictReader(b.MATH.open(encoding="utf-8-sig"))}
    sel = {r["sample_id"]: r for r in b.rows(TABLE / "train420.jsonl")}
    pairs = {(r["current"], r["old"]): r for r in b.rows(TABLE / "pairs.jsonl")}
    train = []
    info = []
    for k, r in zip(ids["fit"], tr, strict=True):
        h = hist[k]
        assert r["i"] == meta[k]["i"]
        msg, old = fact(h, items[h[-1]["q"]], sel[k], pairs)
        new = reorder(tok, r, msg)
        train.append(new)
        info.append(
            dict(
                i=r["i"],
                key=k,
                reason=msg,
                old=old,
                q=h[-1]["q"],
                kind=pairs[h[-1]["q"], old]["kind"] if old else None,
            )
        )
    short = mode == "short"
    p = out / "payload"
    p.mkdir()
    b.save(out / "samples.json", info[:4] if short else info)
    b.save(p / "train.json", train[:4] if short else train)
    b.save(p / "test.json", [])
    shutil.copy(b.PIN, p / "pin.json")
    shutil.copy(HERE.parent / "structure128/worker.py", p / "worker.py")
    cfg = b.load(ROOT / "plain02/payload/config.json")
    cfg.update(mode="reason_" + mode, short=short, trace_labels=starts)
    for f in ("pin.json", "worker.py", "test.json"):
        assert b.sha(p / f) == cfg["files"][f]
    cfg["files"]["train.json"] = b.sha(p / "train.json")
    if mode == "full":
        assert b.load(ROOT / "prior_accept01/check.json")["passed"]
        assert b.load(ROOT / "prior_smoke_read01/check.json")["n"] == 2
        assert (
            cfg["files"]["train.json"]
            == b.load(ROOT / "prior_prep02/payload/config.json")["files"]["train.json"]
        )
        assert train[:4] == b.load(ROOT / "prior_short01/payload/train.json")
        if os.environ.get("DIAG_RESTART"):
            restart = Path(os.environ["DIAG_RESTART"])
            assert restart.is_file() and b.sha(restart) == os.environ["DIAG_RESTART_SHA"]
            shutil.copy(restart, p / "restart.pt")
            cfg["restart"] = "restart.pt"
            cfg["files"]["restart.pt"] = b.sha(restart)
    b.save(p / "config.json", cfg)
    print(
        len(info),
        sum(bool(x["old"]) for x in info),
        max(len(r["tokens"]) + len(r["prompt"]) for r in train),
    )
    return p


if __name__ == "__main__":
    tag, mode = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        p = prepare(out, mode)
        if mode != "local":
            remote(out, p, "short" if mode == "short" else "full")
        (out / "status").write_text("prepared" if mode == "local" else "complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
