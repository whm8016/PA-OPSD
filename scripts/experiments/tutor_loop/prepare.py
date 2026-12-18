"""Construct an independent XES intervention panel and a LongTutor development transfer panel."""

from pathlib import Path
import csv, json, random, re, sys
from collections import Counter, defaultdict
from scripts.experiments.skill_evolution.prepare import norm, digest

base = Path("data/xes3g5m/official/XES3G5M")
prior = Path("outputs/pa_opsd/warm420_bupt_20261215_r1")
gold = Path("outputs/pa_opsd/gold_split_20261120/split_manifest.json")
bank = base / "metadata/questions.json"
src = base / "question_level/train_valid_sequences_quelevel.csv"
q = json.loads(bank.read_text("utf8"))


def leaves(k):
    return sorted({s.split("----")[-1] for s in q[k]["kc_routes"]})


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def rows(f):
    return list(map(json.loads, f.read_text("utf8").splitlines()))


def main(out):
    out.mkdir(parents=True)
    excluded = {
        i.split("||")[0]
        for xs in json.loads(gold.read_text())["ids"].values()
        for i in xs
    }
    dev, train = [
        prior / "panel01/inputs" / f for f in ["dev.jsonl", "neutral420.jsonl"]
    ]
    block = set()
    transfer = []
    for f in (train, dev):
        for x in rows(f):
            p = x["public"][1]["content"]
            k = re.match(r"当前题\n\[(\d+)\]", p)[1]
            H = json.loads(p.split("学情记录\n")[1].split("\n预测诊断")[0])[
                "可引用历史"
            ]
            h = [
                (
                    s[1 : s.index("]")],
                    int(s.endswith("正确")),
                    s.split("时间: ")[1].splitlines()[0],
                )
                for s in H
            ]
            block.update([k] + [z[0] for z in h])
            if f == dev:
                t = p.split("时间: ")[1].splitlines()[0]
                assert all(z[-1] < t for z in h)
                transfer.append(dict(uid=x["id"], k=k, t=t, h=h, public=x["public"]))
    assert len(transfer) == 140
    banned = {norm(q[k]["content"]) for k in block}
    usable = {
        k
        for k, v in q.items()
        if norm(v["content"]) not in banned
        and len(leaves(k)) == 1
        and 3 <= len(norm(v["content"]))
        and len(v["content"]) < 150
        and "image_" not in v["content"]
        and len(leaves(k)[0]) <= 22
    }
    # Roles fixed before model evaluation. Assign each unique normalized stem to one pool.
    rng = random.Random(71215)
    names = {"hold": 96}
    for r in range(1, 4):
        names.update(
            {f"source{r}": 16, f"gate{r}": 24, f"learn{r}": 48, f"confirm{r}": 64}
        )
    stem = {k: norm(q[k]["content"]) for k in usable}
    kc = {k: leaves(k)[0] for k in usable}
    records = defaultdict(list)
    for row in csv.DictReader(src.open(encoding="utf8", newline="")):
        uid = row["uid"]
        if uid in excluded:
            continue
        for k, y, t, a in zip(
            *(
                row[j].split(",")
                for j in ["questions", "responses", "timestamps", "selectmasks"]
            ),
            strict=True,
        ):
            if a == "1" and k in usable and y in ("0", "1") and int(t) > 0:
                records[uid].append((int(t), k, int(y)))
    print("available", len(usable), len(records), flush=True)
    users = sorted(records)
    rng.shuffle(users)
    used = set()
    chosen = set()
    allids = set()
    stats = {}
    for name, n in names.items():
        panel = []
        here = set()
        counts = Counter()
        for limit in [2, 4, 8, 20]:
            for uid in users:
                if len(panel) >= n:
                    break
                if uid in chosen:
                    continue
                seq = sorted(set(z for z in records[uid] if stem[z[1]] not in used))
                inds = [
                    i
                    for i in range(3, len(seq))
                    if not seq[i][2] and counts[stem[seq[i][1]]] < limit
                ]
                rng.shuffle(inds)
                for i in inds[:30]:
                    t, k, _ = seq[i]
                    ds = list(
                        {
                            stem[j]: (j, y, s)
                            for s, j, y in seq[:i]
                            if s < t and stem[j] != stem[k]
                        }.values()
                    )
                    rng.shuffle(ds)
                    ds.sort(key=lambda z: stem[z[0]] not in here)
                    a = next((z for z in ds if kc[z[0]] == kc[k] and z[1]), None)
                    b = next((z for z in ds if kc[z[0]] != kc[k] and z[1]), None)
                    c = next((z for z in ds if not z[1]), None)
                    if not (a and b and c):
                        continue
                    h = [a, b, c]
                    rng.shuffle(h)
                    panel.append(dict(uid=uid, k=k, t=t, h=h))
                    counts[stem[k]] += 1
                    here.update(stem[j] for j in [k] + [z[0] for z in h])
                    chosen.add(uid)
                    break
        stats[name] = [len(panel), len(counts), len(here)]
        print(name, stats[name], flush=True)
        used.update(here)
        for x in panel + ([] if name != "hold" else transfer):
            allids.update([x["k"]] + [z[0] for z in x["h"]])
        write(out / (name + ".json"), panel)
    assert all(stats[k][0] == v for k, v in names.items())
    write(out / "dev.json", transfer)
    write(
        out / "items.json",
        {k: dict(stem=q[k]["content"], kc=leaves(k)) for k in sorted(allids)},
    )
    write(
        out / "manifest.json",
        dict(
            counts=stats,
            blocked=len(block),
            students=len(chosen),
            excluded=len(excluded),
            seed=71215,
            source={
                str(f): digest(f) for f in [gold, bank, src, train, dev, Path(__file__)]
            },
            files={f.name: digest(f) for f in out.glob("*.json")},
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
