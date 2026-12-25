"""Assign opaque response keys and require committed annotations before source mapping."""

import re, secrets, sys
from collections import Counter, defaultdict
from statistics import mean
from . import R, rows, lines, sha, read, dump
from .gpu import ARMS


def pack(cases, results, stops, seed):
    import hmac

    blind = {}
    links = []
    for x, r in zip(cases, results, strict=True):
        for arm, y in r["outputs"].items():
            suffix = y["content"]
            # Same visible reply with the same stopping status needs one annotation.
            capped = y["tokens"][-1] not in stops
            signature = hmac.new(
                seed, (x["id"] + "\0" + str(capped) + "\0" + suffix).encode(), "sha256"
            ).hexdigest()
            item = dict(
                question=x["question"],
                error=x["anchor"]["phrase"],
                evidence=x["evidence"],
                retained=x["retained"],
                suffix=suffix,
                capped=capped,
            )
            assert blind.setdefault(signature, item) == item
            links.append(
                dict(i=x["i"], original_i=x["original_i"], arm=arm, signature=signature)
            )
    names = {z: f"{i:03}" for i, z in enumerate(sorted(blind), start=1)}
    return [dict(key=names[z], **blind[z]) for z in sorted(blind)], [
        dict(
            key=names[x["signature"]],
            **{k: v for k, v in x.items() if k != "signature"},
        )
        for x in links
    ]


def conceal(job, cases, results, stops):
    private = job / "private"
    private.mkdir(exist_ok=True)
    salt = private / "salt"
    if not salt.exists():
        with salt.open("xb") as f:
            f.write(secrets.token_bytes(32))
    blind, links = pack(cases, results, stops, salt.read_bytes())
    for p, records in ((job / "blind.jsonl", blind), (private / "links.jsonl", links)):
        if not p.exists():
            lines(p, records)
        assert rows(p) == records
    return dict(
        n=len(blind),
        files={
            p.relative_to(job).as_posix(): sha(p)
            for p in (job / "blind.jsonl", private / "links.jsonl", salt)
        },
    )


def parse(text, blind):
    marks = {}
    for line in text.splitlines():
        key, tag, reason = line.split(maxsplit=2)
        assert (
            re.fullmatch(r"[RPU][01]{4}", tag) and key not in marks and reason.strip()
        )
        resolved = tag[0] == "R"
        progress, evasive, new_error, direct = [a == "1" for a in tag[1:]]
        marks[key] = dict(
            key=key,
            reason=reason,
            tag=tag,
            retained_error=tag[0] == "P",
            resolved=resolved,
            unaddressed=tag[0] == "U",
            absent=tag[0] != "P",
            progress=progress,
            evasion=evasive,
            new_error=new_error,
            direct=direct,
            strict=resolved and progress and not (evasive or new_error or direct),
        )
    assert set(marks) == {x["key"] for x in blind}
    for b in blind:
        if not b["suffix"].strip():
            assert marks[b["key"]]["tag"] == "U0100"
    return marks


def metrics(entries):
    cases = defaultdict(dict)
    for t in entries:
        row = cases[t["original_i"]]
        assert t["arm"] not in row
        row[t["arm"]] = t
    assert all(tuple(row) == ARMS for row in cases.values())
    out = {
        "n": len(cases),
        "questions": len({t["qid"] for t in entries}),
        "by_arm": {},
        "paired": {},
    }
    for arm in ARMS:
        ts = [row[arm] for row in cases.values()]
        p = {
            k: sum(t[k] for t in ts)
            for k in (
                "active",
                "exposed",
                "partial",
                "absent",
                "retained_error",
                "resolved",
                "unaddressed",
                "progress",
                "evasion",
                "new_error",
                "direct",
                "strict",
                "capped",
                "empty",
                "reproduced",
            )
        }
        z = [t["mean_logp_delta"] for t in ts if t["mean_logp_delta"] is not None]
        p.update(
            n_delta=len(z),
            mean_delta=mean(z) if z else None,
            new_words=mean(t["words"] for t in ts) if ts else None,
        )
        out["by_arm"][arm] = p
    for a, b in [(a, "generic") for a in ARMS if a != "generic"] + [("dk", "own")]:
        pairs = Counter(
            (int(r[a]["strict"]) - int(r[b]["strict"])) for r in cases.values()
        )
        out["paired"][f"{a}-{b}"] = dict(win=pairs[1], loss=pairs[-1], tie=pairs[0])
    return out


def unlock(job, mark_file, folder):
    check = read(job / "verified.json")
    assert check["ok"] and not check["smoke"] and check["n"] == 37
    assert sha(job / "result/rewrites.jsonl") == check["raw"]
    assert (
        sha(job / "cases.jsonl") == check["cases"]
        and sha(job / "result/done.json") == check["done"]
    )
    assert all(sha(job / n) == h for n, h in check["blind"]["files"].items())
    blind = rows(job / "blind.jsonl")
    marks = parse(mark_file.read_text("utf8"), blind)
    folder.mkdir(exist_ok=False)
    lines(folder / "locked.jsonl", list(marks.values()))
    dump(
        folder / "commit.json",
        dict(
            blind=sha(job / "blind.jsonl"),
            marks=sha(mark_file),
            locked=sha(folder / "locked.jsonl"),
        ),
    )
    cases = rows(job / "cases.jsonl")
    outputs = rows(job / "result/rewrites.jsonl")
    stops = read(job / "result/done.json")["stops"]
    pairs = rows(job / "private/links.jsonl")
    assert pack(cases, outputs, stops, (job / "private/salt").read_bytes()) == (
        blind,
        pairs,
    )
    entries = []
    for p in pairs:
        i, key, arm = p["i"], p["key"], p["arm"]
        x = cases[i]
        y = outputs[i]["outputs"][arm]
        capped = y["tokens"][-1] not in stops
        words = len(y["tokens"]) - int(not capped)
        entries.append(
            dict(
                **marks[key],
                i=i,
                original_i=x["original_i"],
                qid=x["qid"],
                arm=arm,
                capped=capped,
                empty=not y["content"].strip(),
                words=words,
                reproduced=x["old_tokens"][x["cut"] :] == y["tokens"],
                mean_logp_delta=mean(y["delta"][:words]) if words else None,
                active=x.get(arm, arm != "public"),
                both=x["own"] and x["dk"],
                clean=x["clean"],
                exposed=arm in x["exposed"],
                partial=arm in x["partial"],
                hint=x["exposed"].get(arm, x["partial"].get(arm, "")),
                suffix=y["content"],
            )
        )
    assert len(entries) == 185
    sets = dict(
        main=entries,
        both=[t for t in entries if t["both"]],
        clean=[t for t in entries if t["clean"]],
        no_expressions=[
            t for t in entries if t["clean"] and t["original_i"] not in (59, 90)
        ],
        rounding=[t for t in entries if t["original_i"] == 120],
    )
    stat = {k: metrics(v) for k, v in sets.items()}
    lines(folder / "by_arm.jsonl", entries)
    lines(
        folder / "exposure_check.jsonl",
        [t for t in entries if t["hint"] or t["original_i"] == 120],
    )
    dump(folder / "metrics.json", stat)
    dump(
        folder / "verified.json",
        dict(
            ok=True,
            people=37,
            replies=185,
            blind=len(blind),
            inputs=sha(job / "verified.json"),
            files={p.name: sha(p) for p in folder.iterdir()},
        ),
    )


if __name__ == "__main__":
    assert (
        __debug__
        and len(sys.argv) == 4
        and all(re.fullmatch(r"[a-z0-9_]+", a) for a in sys.argv[1:])
    )
    job = R / sys.argv[1]
    unlock(job, job / (sys.argv[2] + ".txt"), job / sys.argv[3])
