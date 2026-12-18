"""Can the writer's own follow-up supply supervision for handing the turn back?"""

import sys, re
from pathlib import Path
import numpy as np
from .pack import digest, load, LAB, rows, write, dump, salt
from .model import options, cut, asks, read_tags, outcome, fit, choose
from .learn import groups, SEEDS

MATH = r"多少|几(?!天前)|哪[个种些]|[+\-×÷=＝]|列式|列出|计算|相差|规律是|倍数|余数|除数|总数|数[量字]|大还|小还|相等|奇数|偶数|先算|能被|确定|怎么[算列]|如何|要[加减乘除]|加起来"
BACK = r"\[\d+\]|之前|上次|刚才那道|做过|表现|还记得那"
NEXT = r"(?:[0-9]+|[a-zA-Z□])\s*[+\-−×÷=＝*/]\s*(?:\d+|[a-zA-Z□])|(?:=|＝|等于|就是|得到|应为|答案是)\s*\d+"


def read_q(pack, k):
    data = read_tags(pack, k)
    for r in data:
        r["a"] = []
    for line in (LAB / (k + "_questions.txt")).read_text("utf8").splitlines():
        i, *idx = map(int, line.split())
        r = data[i]
        assert idx and not r["a"] and len(set(idx)) == len(idx)
        for b in idx:
            assert b in options(r) and asks(cut(r, b)) and outcome(r, b)["ok"], (i, b)
        r["a"] = idx
    return data


def sentence(r, b):
    a = [0] + r["ends"]
    return re.sub(r"\s", "", r["t"][a[b - 1] : a[b]])


def questions(r):
    return [b for b in options(r) if asks(cut(r, b))]


def lex(s):
    return bool(re.search(MATH, s) and not re.search(BACK, s))


def weak(r, b):
    return b < len(r["ends"]) and bool(re.search(NEXT, sentence(r, b + 1)))


def features(r, b, mode):
    s = sentence(r, b)
    n = len(cut(r, b)) / 100
    f = dict(
        offset=1.0,
        prior=n,
        prior2=n**2,
        idx=b / 5,
        short=float(n < 0.7),
        long=float(n > 1.5),
        size=len(s) / 30,
    )
    if mode == "length":
        return f
    for k, pattern in enumerate(
        [
            MATH,
            BACK,
            r"\d",
            r"[+\-×÷=＝]",
            r"几|多少",
            r"算|列|确定|画",
            r"记得|以前|表现|开心|做对",
            r"发现|结果|答案|最后|我们一起",
            r"第一|第二|先|如果|假设",
            r"告诉|试|看",
            r"能不能|是不是|还记得|对吗|好吗",
        ]
    ):
        f["hint" + str(k)] = float(bool(re.search(pattern, s)))
    f["lex"] = float(lex(s))
    s = re.sub(r"\d+", "#", s)
    for j in range(len(s) - 1):
        f["gram" + s[j : j + 2]] = 0.3
    return f


def make(r, mode="full", tag=None):
    B = questions(r)
    F = [features(r, b, mode) for b in B]
    # The sentinel sends the full unmodified reply, even if this is also a question.
    obj = dict(i=r["i"], q=r["q"], B=B + [len(r["ends"])], F=F + [{}])
    if tag:
        labels = [weak(r, b) if tag == "weak" else b in r["a"] for b in B]
        obj["y"] = np.array(labels + [not any(labels)], bool)
    return obj


def suggested(r):
    B = questions(r)
    n = len(r["ends"])
    return dict(
        lex=next((b for b in B if lex(sentence(r, b))), n),
        next_math=next((b for b in B if weak(r, b)), n),
        lex110=next((b for b in B if lex(sentence(r, b)) and len(cut(r, b)) >= 110), n),
    )


def run(out, smoke):
    out.mkdir()
    root = out.parent
    pack = root / "pack02"
    for f, h in load(root / "fit01/lock.json").items():
        assert digest(Path(f)) == h
    paths = [
        Path(__file__),
        root / "追问约定.md",
        LAB / "train_questions.txt",
        root / "fit01/lock.json",
    ]
    tr = read_q(pack, "train")
    X = {m: [make(r, m, "gold") for r in tr] for m in ("length", "full")}
    weakset = [make(r, tag="weak") for r in rows(pack / "train.jsonl")]
    available = [x for x in weakset if len(x["B"]) > 1]
    if smoke:
        short = [x for x in available if not x["y"][-1]][:2] + [
            x for x in available if x["y"][-1]
        ][:2]
        assert len(short) == 4
        m = fit(short)
        dump(out / "model.json", m)
        assert m == load(out / "model.json")
        dump(
            out / "proof.json",
            dict(
                ids=[x["i"] for x in short],
                picks=[x["B"][choose(x, m)] for x in short],
                log=m["log"],
                files={str(f): digest(f) for f in paths},
            ),
        )
        print(m["log"])
        return
    for f, h in load(root / "qshort01/proof.json")["files"].items():
        assert digest(Path(f)) == h
    plain = rows(pack / "all.jsonl")
    test = {k: [make(r, k) for r in plain] for k in X}
    wh = fit(available)
    wpos = fit([x for x in available if not x["y"][-1]])
    print(
        "weak",
        len(available),
        wpos["log"]["n"],
        "annotated",
        sum(bool(r["a"]) for r in tr),
    )
    write(
        out / "signals.jsonl",
        [dict(i=x["i"], q=x["q"], B=x["B"], y=x["y"].tolist()) for x in available],
    )
    for seed in SEEDS:
        mem = {k: [] for k in ("live", "fixed", "length", "shuffle", "random")}
        cur = {k: None for k in mem}
        log = []
        for stage, batch in enumerate(groups(tr, seed)[:3], 1):
            pool = [i for i in batch if len(X["full"][i]["B"]) > 1]
            event = {}
            for k in mem:
                xx = X["length" if k == "length" else "full"]

                def priority(i):
                    x = xx[i]
                    pred = x["B"][choose(x, None if k == "fixed" else cur[k])]
                    return (
                        0
                        if k == "random"
                        else int(
                            pred in tr[i]["a"]
                            or not tr[i]["a"]
                            and pred == len(tr[i]["ends"])
                        ),
                        salt(seed, tr[i]["i"]),
                    )

                ids = (
                    sorted(pool, key=priority)[:8]
                    if k != "shuffle"
                    else event["live"]["ids"]
                )
                mem[k] += ids
                cur[k] = fit([xx[i] for i in mem[k]], seed if k == "shuffle" else None)
                event[k] = dict(ids=ids, loss=cur[k]["log"])
            if stage == 1:
                assert cur["live"] == cur["fixed"]
            log.append(event)
        cur.update(
            weak=wh,
            positive=wpos,
            supervised=fit([x for x in X["full"] if len(x["B"]) > 1]),
        )
        folder = out / str(seed)
        folder.mkdir()
        dump(folder / "weights.json", cur)
        dump(folder / "log.json", log)
        assert cur == load(folder / "weights.json")
        preds = []
        for i, r in enumerate(plain):
            picks = suggested(r)
            for k, m in cur.items():
                x = test["length" if k == "length" else "full"][i]
                picks["q_" + k] = x["B"][choose(x, m)]
            if r["image"]:
                picks = dict.fromkeys(picks, len(r["ends"]))
            preds.append(dict(i=r["i"], q=r["q"], arm=r["arm"], picks=picks))
        write(folder / "choices.jsonl", preds)
        paths.extend(
            [folder / k for k in ("weights.json", "log.json", "choices.jsonl")]
        )
        print(
            seed,
            [
                (
                    len(e["live"]["ids"]),
                    len(set(e["live"]["ids"]) & set(e["fixed"]["ids"])),
                )
                for e in log
            ],
        )
    dump(out / "lock.json", {str(f): digest(f) for f in paths})


if __name__ == "__main__":
    run(Path(sys.argv[1]), "short" in sys.argv)
