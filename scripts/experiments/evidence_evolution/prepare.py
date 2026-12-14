"""Materialize disjoint question and learner banks for bounded history access."""

import csv
import hashlib
import io
import itertools
import json
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.experiments.skill_evolution.prepare import digest, norm


def h(v):
    return int.from_bytes(
        hashlib.blake2b(str(v).encode(), digest_size=8, key=b"access14").digest(), "big"
    )


def save(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf8")


def xes(files):
    gold = Path("outputs/pa_opsd/gold_split_20261120")
    meta = Path("data/xes3g5m/official/XES3G5M")
    m = gold / "split_manifest.json"
    exclude = {
        int(j.split("||")[0])
        for v in json.loads(m.read_text())["ids"].values()
        for j in v
    }
    bank = meta / "metadata/questions.json"
    src = meta / "question_level/train_valid_sequences_quelevel.csv"
    files.extend([m, bank, src])
    q = json.loads(bank.read_text("utf8"))
    bad = set()
    for f in ("train", "prompts"):
        p = gold / f"development/{f}.jsonl"
        files.append(p)
        for l in p.read_text("utf8").splitlines():
            k = (
                json.loads(l)["messages"][1]["content"]
                .split("### CURRENT QUESTION\n[")[1]
                .split("]")[0]
            )
            bad.add(norm(q[k]["content"]))
    items = {}
    for k, v in q.items():
        stem = norm(v["content"])
        tags = {r.split("----")[-1].strip() for r in v["kc_routes"]} - {""}
        if len(stem) >= 4 and tags and stem not in bad:
            items[int(k)] = (str(h(stem)), tags)

    def users():
        seqs = defaultdict(list)
        with src.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                u = int(row["uid"])
                if u in exclude:
                    continue
                for k, y, t, mk in zip(
                    *(
                        row[j].split(",")
                        for j in ("questions", "responses", "timestamps", "selectmasks")
                    ),
                    strict=True,
                ):
                    if mk == "1" and int(k) in items and y in ("0", "1") and int(t) > 0:
                        seqs[u].append((int(t) // 1000, int(k), int(y)))
        for u in list(seqs):
            yield u, seqs.pop(u)

    return items, users()


def ednet(files, n, start=0):
    p = Path("data/ednet/contents/contents/questions.csv")
    src = Path("data/ednet/EdNet-KT1.zip")
    files.extend([p, src])
    answers = {}
    items = {}
    for r in csv.DictReader(p.open()):
        k = int(r["question_id"][1:])
        if r["correct_answer"] in list("abcd") and r["tags"] not in ("-1", ""):
            answers[k] = r["correct_answer"]
            items[k] = (r["bundle_id"], set(r["tags"].split(";")))

    def users():
        with zipfile.ZipFile(src) as z:
            for f in z.filelist[1 + start : n + 1]:
                if not f.filename.startswith("KT1/u"):
                    continue
                rows = []
                for t, _, qid, a, d in list(
                    csv.reader(io.StringIO(z.read(f).decode()))
                )[1:]:
                    k = int(qid[1:])
                    if k in items and a in list("abcd") and float(d) >= 0:
                        rows.append(
                            (
                                int(t) // 1000,
                                k,
                                int(a == answers[k]),
                                int(t) // 1000 + int(float(d) // 1000) + 1,
                            )
                        )
                yield int(f.filename[5:-4]), rows

    return items, users()


def build(o, ds, n, start=0, source=None):
    files = [Path(__file__)]
    items, users = xes(files) if ds == "xes" else ednet(files, n, start)
    group = {k: a for k, (a, b) in items.items()}
    role = {
        k: int(np.searchsorted([54, 77, 86], h("q" + a) % 100, side="right"))
        for k, a in group.items()
    }
    save(
        o / "items.json",
        {k: [role[k], g, sorted(tags)] for k, (g, tags) in items.items()},
    )
    results = defaultdict(list)
    ref = defaultdict(lambda: [0, 0])
    refusers = []
    counts = Counter()
    allu = set()
    for u, seq in users:
        assert u not in allu
        allu.add(u)
        split = int(np.searchsorted([18, 56, 73], h("u" + str(u)) % 100, side="right"))
        if source is not None:
            split = 3
        counts[split] += 1
        seq.sort()
        seen = set()
        if not split:
            refusers.append(u)
            for a in seq:
                t, k, y = a[:3]
                if not role[k] and k not in seen:
                    ref[k][0] += 1
                    ref[k][1] += y
                    seen.add(k)
            continue
        history = []
        possible = []
        for t, rows in itertools.groupby(seq, key=lambda x: x[0]):
            rows = list(rows)
            targets = [
                k for _, k, *_ in rows if role[k] == split and group[k] not in seen
            ]
            if targets and len(history) >= 32:
                k = min(targets, key=lambda i: h((u, i)))
                if sum(r[1] == k for r in rows) == 1:
                    past = [e for e in history[-64:] if e[3] < t][-32:]
                    if len(past) == 32:
                        y = next(r[2] for r in rows if r[1] == k)
                        possible.append((h((u, k, t)), (u, t, k, y), past))
            for a in rows:
                _, k, y = a[:3]
                if not role[k] and group[k] not in seen:
                    history.append((t, k, y, a[3] if len(a) > 3 else t))
                seen.add(group[k])
        for _, idx, past in sorted(possible)[:12]:
            results[split].append((idx, past))
    save(o / "reference.json", {"users": refusers, "counts": ref})
    if source is not None:
        assert digest(o / "items.json") == digest(source / "items.json")
        (o / "reference.json").write_bytes((source / "reference.json").read_bytes())
        files.extend([source / "reference.json", source / "manifest.json"])
        earlier = set(json.loads((source / "reference.json").read_text())["users"])
        for split_name in ["fit", "dev", "test"]:
            earlier.update(np.load(source / f"{split_name}.npz")["idx"][:, 0])
        assert earlier.isdisjoint(allu)
        save(
            o / "fresh.json",
            {"start_exclusive": start, "end": n, "users": len(allu), "overlap": 0},
        )
    summary = {}
    for s, name in enumerate(["fit", "dev", "test"], 1):
        if source is not None and s != 3:
            continue
        idx, past = zip(*results[s])
        i = np.asarray(idx, dtype=np.int64)
        a = np.asarray(past, dtype=np.int64)
        assert np.all(a[:, :, 3] < i[:, 1, None])
        code = np.array(
            [
                float(bool(items[k][1] & items[j][1]))
                for k, arr in zip(i[:, 2], a[:, :, 1])
                for j in arr
            ],
            np.int8,
        ).reshape(-1, 32)
        np.savez_compressed(o / f"{name}.npz", idx=i, history=a, related=code)
        summary[name] = [
            len(i),
            len(set(i[:, 0])),
            len(set(i[:, 2])),
            digest(o / f"{name}.npz"),
        ]
    save(
        o / "manifest.json",
        {
            "source": {str(f): digest(f) for f in files},
            "ds": ds,
            "n": n,
            "users": counts,
            "splits": summary,
        },
    )
    print(summary)


if __name__ == "__main__":
    o = Path(sys.argv[1])
    o.mkdir(parents=True, exist_ok=False)
    with (o / "log.txt").open("w", encoding="utf8") as log:
        try:
            build(o, sys.argv[2], int(sys.argv[3]))
            log.write("complete")
        except Exception:
            traceback.print_exc(file=log)
            raise
