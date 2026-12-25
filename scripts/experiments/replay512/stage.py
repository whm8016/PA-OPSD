"""Join each completed arm to the exact prior judge requests, retaining old scores only for identical inputs."""

import re, time
from . import R, P, ORDER, EOS, sha, read, rows, lines
from ..instructional_correctness.analyze import collect
from ..instructional_correctness.prepare import messages, digest, SYSTEM, MODEL, URL
from ..dk_teacher128.grade import deck
from ..skill_evolution.transfer import ssh, scp, host
from ..core26 import GPU, PORT


def prepare():
    c = read(P / "config.json")
    assert c["prompt"] == SYSTEM and c["model"] == MODEL and c["endpoint"] == URL
    assert c["weights"] == {
        k: x["weights"] for k, x in read(R / "plan.json")["groups"].items()
    }
    data, panel, ledger = collect(P)
    assert sum(x["calls"] for x in ledger.values()) == 983
    return data, panel


def validate(arm, xs, ys):
    assert len(xs) == len(ys) == 140 and len({x["id"] for x in xs}) == 140
    drift = []
    for i, (x, y) in enumerate(zip(xs, ys, strict=True), 1):
        assert all(x[k] == y[k] for k in ("id", "prediction", "prompt"))
        t = y["tokens"]
        assert 0 < len(t) <= 512 and not EOS.intersection(t[:-1])
        assert y["finish"] == ("eos" if t[-1] in EOS else "length") and (
            len(t) == 512 or t[-1] in EOS
        )
        if x["tokens"] != t[:192]:
            drift.append(i)
        if x["tokens"] == t:
            assert x["content"] == y["content"]
    return drift


def fetch(job, arm, dest):
    src = job / "result" / (arm + ".jsonl")
    if src.exists() and (job / "verified.json").exists():
        assert sha(src) == read(job / "returned.json")["files"]["result/" + src.name]
        if not dest.exists():
            dest.write_bytes(src.read_bytes())
        assert sha(src) == sha(dest)
        return
    remote = read(job / "launched.json")["remote"]
    assert (
        remote == "opsd-bupt/runs/adaptive_" + R.name + "/" + job.name
        and re.fullmatch("full[0-9]+", job.name)
    )
    assert arm in ORDER and PORT == 21592
    item = "result/" + arm + ".jsonl"
    check = (
        'set -eu; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '
        + GPU
        + "; cd "
        + remote
        + "; "
    )
    for _ in range(240):
        result = ssh(
            check
            + f'test ! -s exitcode || test "$(cat exitcode)" = 0; if test -f {item} && test "$(wc -l <{item})" = 140; then sha256sum bind.json {item}; fi'
        )
        if result.strip():
            b, h = [s.split()[0] for s in result.splitlines()]
            assert b == sha(job / "payload/bind.json")
            if not dest.exists():
                scp(host + ":" + remote + "/" + item, str(dest))
            assert sha(dest) == h
            return
        time.sleep(30)
    raise TimeoutError(arm)


def bind(arm, ys, old):
    data, panel = old
    prev = [x for x in panel if x["arm"] == arm]
    m = read(R / "plan.json")["groups"][arm]
    assert sha(m["old"]) == m["sha"]
    xs = rows(m["old"])
    drift = validate(arm, xs, ys)
    sc, refs = deck.source()
    gold = {r["_key"]: r["content"] for r in refs}
    links = []
    official = []
    ic = []
    for i, (x, y, r) in enumerate(zip(xs, ys, prev, strict=True)):
        assert r["id"] == y["id"] and i + 1 == r["i"]
        d = data[r["uid"]]
        assert d["MODEL"] == x["content"] and d["GOLD"] == gold[x["id"]]
        new = dict(d, MODEL=y["content"])
        uid = digest(messages(new))
        same = uid == r["uid"]
        assert same == (x["content"] == y["content"])
        if not same or r["status"] == "failed":
            ic.append(dict(uid=uid, data=new))
        if not same or r["scores"] is None:
            pred, ref = map(sc._norm_text, [y["content"], new["GOLD"]])
            official.append(
                dict(
                    slot=f"{arm}_{i:03}",
                    id=x["id"],
                    arm=arm,
                    pred=pred,
                    gold=ref,
                    key=deck.bind(sc, pred, ref),
                )
            )
        links.append(
            dict(
                id=x["id"],
                i=i + 1,
                q=r["q"],
                arm=arm,
                uid=uid,
                prior=r["uid"],
                same=same,
                prefix=i + 1 not in drift,
                old_length=len(x["tokens"]),
                old_stop=x["tokens"][-1] in EOS,
                length=len(y["tokens"]),
                finish=y["finish"],
            )
        )
    assert len(set(x["uid"] for x in ic)) == len(ic)
    return {"panel": links, "official": official, "ic": ic}


def stage(job, dest, arm, old):
    dest.mkdir(exist_ok=True)
    f = dest / "responses.jsonl"
    fetch(job, arm, f)
    jobs = bind(arm, rows(f), old)
    for k, xs in jobs.items():
        name = dest / (k + ".jsonl")
        if not name.exists():
            lines(name, xs)
        assert rows(name) == xs
    print(
        "verified",
        arm,
        sha(f),
        {k: len(v) for k, v in jobs.items()},
        "drift",
        sum(not x["prefix"] for x in jobs["panel"]),
    )
    return jobs
