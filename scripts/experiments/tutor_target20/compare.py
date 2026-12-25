"""After label lock only, recover the assignment, pair students and trace exact CE positions."""

import csv
import re
from collections import Counter, defaultdict
from statistics import median

from tokenizers import Tokenizer

from ..dk_teacher128 import dump, lines, read, rows, sha
from .__main__ import JOBS, TOK, checked
from .cases import supplement
from .review import locked
from .targets import EOS, build, key
from .view import report

ARMS = ("old", "new")
FIELDS = ("E", "D", "U", "P", "full", "part", "wrong_answer", "disclosed", "Pn")
REF = re.compile(r"[\[【]\s*(\d+)\s*[\]】]")


def locate(text, snippet, tk, roll, index=None):
    # zero-based character offsets, one-based target positions, inclusive
    assert snippet and snippet in text
    start = text.index(snippet) if index is None else index
    end = start + len(snippet)
    assert text[start:end] == snippet
    encoded = tk.encode(text, add_special_tokens=False)
    assert roll["gold"] == encoded.ids + [EOS] and len(roll["gold"]) == len(
        roll["ce_gradient"]
    )
    positions = [j for j, (a, b) in enumerate(encoded.offsets) if a < end and b > start]
    assert positions == list(range(min(positions), max(positions) + 1))
    assert (
        encoded.offsets[positions[0]][0] <= start
        and encoded.offsets[positions[-1]][1] >= end
    )
    assert all(roll["keep"][p] == 1 for p in positions)
    norms = [roll["ce_gradient"][p] for p in positions]
    assert min(norms) > 0
    return dict(
        quote=snippet,
        char_start=start,
        char_end_exclusive=end,
        first=positions[0] + 1,
        last=positions[-1] + 1,
        n=len(positions),
        token_ids=[encoded.ids[p] for p in positions],
        ce_logits_norm=norms,
        minimum=min(norms),
        maximum=max(norms),
    )


def metric(label):
    if label is None:
        return None
    m = {k: label["main"] == k for k in "EDUP"}
    m.update(
        full=label["disclosure"] == "c",
        part=label["disclosure"] == "f",
        wrong_answer=label["disclosure"] == "w",
        disclosed=label["disclosure"] != "n",
        Pn=(label["main"] + label["disclosure"] == "Pn"),
    )
    assert sum(m[k] for k in "EDUP") == 1 and m["disclosed"] == sum(
        m[k] for k in ("full", "part", "wrong_answer")
    )
    return m


def bind_verified(deck, labels):
    exam, docs, bind, meta = build()
    assert (
        read(checked(deck, "questions.json")) == exam
        and rows(checked(deck, "deck.jsonl")) == docs
        and rows(checked(deck, "bindings.jsonl")) == bind
    )
    board = read(checked(deck, "manifest.json"))
    assert all(board[k] == v for k, v in meta.items()) and board["evidence"] == sha(
        checked(deck, "bindings.jsonl")
    )
    fixed, contract = locked(deck, checked(labels, "review.tsv"))
    assert fixed == rows(checked(labels, "labels.jsonl"))
    assert read(checked(labels, "manifest.json")) == dict(
        contract, labels=sha(checked(labels, "labels.jsonl"))
    )
    assert len(fixed) == len(docs) == 155
    qseen = {}
    known = {}
    occ = defaultdict(list)
    valid = read(checked("witness01", "answers.json"))
    tk = Tokenizer.from_file(str(TOK))
    logs = {
        s: rows(JOBS[a] / "result/rollouts.jsonl")
        for s, a in zip(ARMS, ("a", "b"), strict=True)
    }
    for x in bind:
        i = x["i"]
        t = x["text_only"]
        x["statement"] = exam[x["question"]] if t else None
        x["calculation"] = valid[x["question"]] if t else None
        for side in ARMS:
            item = x[side]
            h = item["key"]
            j = item["j"]
            assert h == key(x["q"], item["text"])
            raw = logs[side][i - 1]
            assert raw["id"] == x["id"] and item["tokens_with_eos"] == len(raw["gold"])
            item["refs"] = [a for a in REF.findall(item["text"]) if a != x["q"]]
            item["label"] = None
            item["metrics"] = None
            item["excerpt_position"] = None
            item["code"] = None
            if t:
                assert (
                    j
                    and docs[j - 1]["text"] == item["text"]
                    and docs[j - 1]["question"] == x["question"]
                )
                assert docs[j - 1]["statement"] == x["statement"]
                r = fixed[j - 1]
                item["label"] = r
                item["code"] = r["main"] + r["disclosure"]
                assert known.setdefault(h, r) == r
                assert (
                    qseen.setdefault((x["statement"], item["text"]), item["code"])
                    == item["code"]
                )
                occ[h].append([i, side])
                item["metrics"] = metric(r)
                item["excerpt_position"] = locate(item["text"], r["excerpt"], tk, raw)
            else:
                assert j is None
        if not x["replaced"]:
            for field in (
                "text",
                "key",
                "label",
                "code",
                "tokens_with_eos",
                "j",
                "metrics",
            ):
                assert x["old"][field] == x["new"][field]
        assert x["replaced"] == (x["old"]["key"] != x["new"]["key"])
    assert sum(len(v) for v in occ.values()) == 164 and len(known) == 155
    assert all(len(v) == 1 or len(v) == 2 and v[0][0] == v[1][0] for v in occ.values())
    return bind, board, occ, logs, tk


def summarize(part):
    n = len(part)
    ts = [x for x in part if x["text_only"]]
    m = len(ts)
    qset = sorted({x["q"] for x in ts})
    assert n and m
    totals = {}
    for side in ARMS:
        counts = {k: sum(x[side]["metrics"][k] for x in ts) for k in FIELDS}
        assert sum(counts[k] for k in "EDUP") == m
        assert (
            sum(counts[k] for k in ("full", "part", "wrong_answer"))
            == counts["disclosed"]
        )
        lengths = [x[side]["tokens_with_eos"] for x in part]
        totals[side] = dict(
            **counts,
            cross=dict(Counter(x[side]["code"] for x in ts)),
            tokens_eos=sum(lengths),
            min_tokens=min(lengths),
            max_tokens=max(lengths),
            median_tokens=median(lengths),
            above192=sum(a > 192 for a in lengths),
            explicit_other_qid=sum(bool(x[side]["refs"]) for x in part),
        )
    changes = {}
    for f in FIELDS:
        groups = {
            str(a) + str(b): [
                x["i"]
                for x in ts
                if x["old"]["metrics"][f] == a and x["new"]["metrics"][f] == b
            ]
            for a in (0, 1)
            for b in (0, 1)
        }
        assert sum(len(v) for v in groups.values()) == m
        assert len(groups["10"]) + len(groups["11"]) == totals["old"][f]
        assert len(groups["01"]) + len(groups["11"]) == totals["new"][f]
        diffs = {
            q: [
                int(x["new"]["metrics"][f]) - int(x["old"]["metrics"][f])
                for x in ts
                if x["q"] == q
            ]
            for q in qset
        }
        byq = {q: sum(vals) for q, vals in diffs.items()}
        changes[f] = dict(
            yes_to_no=groups["10"],
            no_to_yes=groups["01"],
            both=groups["11"],
            neither=groups["00"],
            delta=sum(byq.values()),
            delta_per_person=sum(byq.values()) / m,
            question_average=sum(sum(a) / len(a) for a in diffs.values()) / len(diffs),
            by_question={q: v for q, v in byq.items() if v},
        )
    return dict(
        total=n,
        questions=len({x["q"] for x in part}),
        text=m,
        text_questions=len(qset),
        image=n - m,
        counts=totals,
        main_changes=dict(
            Counter(x["old"]["code"][0] + x["new"]["code"][0] for x in ts)
        ),
        flips=dict(Counter(x["old"]["code"] + "-" + x["new"]["code"] for x in ts)),
        changes=changes,
    )


def question_counts(bind):
    out = []
    for q in sorted({x["q"] for x in bind}, key=int):
        z = [x for x in bind if x["q"] == q]
        text = z[0]["text_only"]
        assert all(x["text_only"] == text for x in z)
        r = dict(
            q=q,
            question=z[0]["question"],
            text=text,
            n=len(z),
            replaced=sum(x["replaced"] for x in z),
            people=",".join(str(x["i"]) for x in z),
        )
        for side in ARMS:
            for f in FIELDS:
                r[side + "_" + f] = (
                    sum(x[side]["metrics"][f] for x in z) if text else None
                )
        out.append(r)
    return out


def csvout(path, data):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    with path.open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.DictReader(f)) == [
            {k: "" if v is None else str(v) for k, v in x.items()} for x in data
        ]


def replay(deck, labels):
    bind, board, occ, logs, tk = bind_verified(deck, labels)
    groups = {
        k: summarize(z)
        for k, z in (
            ("all", bind),
            ("replaced", [x for x in bind if x["replaced"]]),
            ("fallback", [x for x in bind if not x["replaced"]]),
        )
    }
    assert [x["total"] for x in groups.values()] == [128, 115, 13] and [
        x["text"] for x in groups.values()
    ] == [82, 73, 9]
    for f in FIELDS:
        assert (
            not groups["fallback"]["changes"][f]["yes_to_no"]
            and not groups["fallback"]["changes"][f]["no_to_yes"]
        )
        for k in ARMS:
            assert (
                groups["all"]["counts"][k][f]
                == groups["replaced"]["counts"][k][f]
                + groups["fallback"]["counts"][k][f]
            )
    cases = supplement(bind, tk, logs, locate)
    table = question_counts(bind)
    assert (
        len(table) == 57
        and sum(t["n"] for t in table) == 128
        and sum(t["text"] for t in table) == 37
    )
    summary = dict(
        inputs=board,
        labels_sha=sha(checked(labels, "labels.jsonl")),
        groups=groups,
        duplicate_keys={h: v for h, v in occ.items() if len(v) > 1},
        supplement_positions=[x["i"] for x in cases],
        model_calls=0,
        api=0,
        updates=0,
        scope="Training target texts only, no development or student generation.",
    )
    return summary, bind, cases, table


def stats_table(summary):
    records = []
    for cohort, grp in summary["groups"].items():
        for side, count in grp["counts"].items():
            record = dict(
                cohort=cohort,
                side=side,
                **{
                    k: grp[k]
                    for k in ("total", "questions", "text", "text_questions", "image")
                },
            )
            record.update({k: v for k, v in count.items() if k != "cross"})
            records.append(record)
    return records


def run(cmd, d, *args):
    if cmd == "audit":
        deck, labels = args
        s, bind, cases, table = replay(deck, labels)
        dump(d / "summary.json", s)
        lines(d / "paired.jsonl", bind)
        lines(d / "supplement.jsonl", cases)
        csvout(d / "by_question.csv", table)
        csvout(d / "counts.csv", stats_table(s))
        report(d, s, bind, cases)
        for k, g in s["groups"].items():
            print(
                k,
                g["total"],
                g["text"],
                g["counts"]["old"]["cross"],
                g["counts"]["new"]["cross"],
            )
    elif cmd == "verify":
        from .validate import run as verify

        verify(d, *args)
    else:
        raise ValueError(cmd)
