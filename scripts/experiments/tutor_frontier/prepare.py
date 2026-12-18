"""Cross two student errors. No held-out answer keys leave the local machine."""

import re, random, sys, json, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction
from scripts.experiments.skill_evolution.prepare import norm
from .task import calc, OPS, contrast, stamp


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text("utf8"))


def save(p, x):
    with p.open("x", encoding="utf8") as a:
        json.dump(x, a, ensure_ascii=False, indent=1)


gsm = Path("data/gsm8k/grade-school-math/grade_school_math/data")
bank = Path("outputs/pa_opsd/cf_math_20261214_r5/pool01/bank.json")
sv = Path("data/svamp/78e7276/SVAMP.json")


def stem(q):
    return re.sub(r"\d+", "N", norm(q))


def record(k, q, goal, eq, ans, domain):
    m = re.fullmatch(r"(\d+)([-+*/])(\d+)", eq.replace(" ", ""))
    if not m:
        return
    a, o, b = m.groups()
    a, b = int(a), int(b)
    if not (2 <= min(a, b) and max(a, b) <= 500 and a != b and a * b <= 10000):
        return
    if o in "+*":
        a, b = max(a, b), min(a, b)
    if a < b or calc(a, o, b) != Fraction(str(ans)):
        return
    alt = [
        v
        for v in OPS
        if v != o and calc(a, v, b).denominator == 1 and calc(a, v, b) != calc(a, o, b)
    ]
    if len(alt) < 2:
        return
    return dict(
        uid=stamp(domain + str(k)),
        q=q,
        goal=goal,
        a=a,
        b=b,
        op=o,
        alts=alt,
        source=domain,
        index=k,
    )


def records():
    out = defaultdict(list)
    for name in ["test", "train"]:
        for i, line in enumerate(
            (gsm / (name + "_socratic.jsonl")).open(encoding="utf8")
        ):
            z = json.loads(line)
            ls = z["answer"].splitlines()
            first = ls[0]
            if len(ls) < 3 or first.count("<<") != 1 or " ** " not in first:
                continue
            g = first.split(" ** ")[0]
            m = re.search(r"<<([^=<>]+)=(\d+)>>", first)
            if not m or not g.endswith("?") or len(g) > 160 or len(z["question"]) > 500:
                continue
            x = record(i, z["question"], g, m[1], m[2], name)
            if x:
                out[name].append(x)
    for k, v in read(bank).items():
        x = record(k, v["t"], "求题目要求的量。", v["e"], v["a"], "xes")
        if x:
            out["xes"].append(x)
    for v in read(sv):
        if v["Equation"].count("(") != 1 or v["Equation"].count(")") != 1:
            continue
        eq = re.sub(r"\.0\b", "", v["Equation"]).strip(" ()")
        if not set(re.findall(r"\d+", eq)) <= set(
            re.findall(r"\d+", v["Body"] + " " + v["Question"])
        ):
            continue
        x = record(v["ID"], v["Body"], v["Question"], eq, v["Answer"], "svamp")
        if x:
            out["svamp"].append(x)
    return out


def main(p):
    p.mkdir(parents=True)
    bundle = p / "packet"
    bundle.mkdir()
    rng = random.Random(20261215)
    r = records()
    print({k: Counter(z["op"] for z in xs) for k, xs in r.items()})
    avoid = {stem(x["q"]) for k in ("test", "svamp", "xes") for x in r[k]}
    pools = {}
    used = set()
    xs = r["train"]
    rng.shuffle(xs)
    valid = {o: [] for o in OPS}
    for x in xs:
        key = stem(x["q"])
        if key not in avoid and key not in used:
            valid[x["op"]].append(x)
            used.add(key)
    print("dedup", [(o, len(v)) for o, v in valid.items()])
    for name, n in [
        ("probe", 4),
        ("gate1", 12),
        ("gate2", 12),
        ("gate3", 12),
        ("round1", 48),
        ("round2", 48),
        ("round3", 48),
    ]:
        group = [valid[o].pop() for o in OPS for _ in range(n)]
        rng.shuffle(group)
        pools[name] = group
        save(bundle / (name + ".json"), group)
    save(bundle / "items.json", {})
    keys = {}
    for name, n in [("test", 64), ("xes", 999), ("svamp", 999)]:
        pool = []
        for o in OPS:
            arr = [x for x in r[name] if x["op"] == o]
            rng.shuffle(arr)
            pool += arr[:n]
        rng.shuffle(pool)
        keys[name] = pool
        rows = []
        for x in pool:
            wrong = rng.choice(x["alts"])
            x["wrong"] = wrong
            for j, v in enumerate(contrast(x, wrong)):
                rid = stamp(x["uid"] + "-" + str(j) + "-" + str(rng.random()))
                rows.append(dict(id=rid, **v))
                x.setdefault("ids", []).append(rid)
        rng.shuffle(rows)
        save(bundle / (name + ".json"), rows)
        print(name, len(pool), Counter(x["op"] for x in pool))
    seen = set()
    seenumbers = set()
    for name, xs in pools.items():
        assert not {stem(x["q"]) for x in xs} & seen
        seen.update(stem(x["q"]) for x in xs)
        if name.startswith("round"):
            seenumbers.update((x["a"], x["b"]) for x in xs)
    assert not seen & avoid
    save(p / "keys.json", keys)
    save(
        p / "data.json",
        dict(
            seed=20261215,
            train={k: len(v) for k, v in pools.items()},
            test={k: len(v) for k, v in keys.items()},
            new_pairs={
                k: sum((x["a"], x["b"]) not in seenumbers for x in v)
                for k, v in keys.items()
            },
            inputs={
                str(a): sha(a)
                for a in [
                    bank,
                    sv,
                    *[gsm / (n + "_socratic.jsonl") for n in ("train", "test")],
                    Path(__file__),
                ]
            },
        ),
    )
    save(
        bundle / "manifest.json",
        dict(files={f.name: sha(f) for f in bundle.glob("*.json")}),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
