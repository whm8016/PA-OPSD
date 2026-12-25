"""Replay sealed BUPT responses offline and prepare the paired zero-update screen."""

import argparse
import json
import shutil
from pathlib import Path

from ...dk_teacher128 import BASE, lines
from ...education21.probe import BUNDLE, FIT, PIN, TRAIN
from .. import history_audit
from ..common import prompt, rows, tokenizer
from . import contrast as co
from . import policy, review, value
from .panel import dump, read, sha

GPU = BUNDLE.parents[2] / "correction22_20261220_r1/experience_fit03/payload/gpu.py"
GPU_SHA = "c474ba99ecdda5444ca2c6ac0bf9791d87a26484d2f77d0b456f34b0f4b22f31"
ARMS = {"P": "public", "E": "lesson", "C": "generic"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Replay(review.Reviewer):
    """No provider, credentials, retries or connection on this route."""

    def __init__(self, root):
        self.path = root / "calls"
        self.seen = set()

    def create(self, **params):
        params["max_completion_tokens"] = 4096
        key = review.deck.digest(params)
        claim = read(self.path / (key + ".claim"))
        require(
            claim == {"key": key, "params": params, "endpoint": review.deck.GATEWAY},
            "claim mismatch",
        )
        file = self.path / (key + ".json")
        require(
            file.is_file() and read(file)["finish_reason"] == "stop",
            "incomplete response",
        )
        self.seen.add(key)
        return super().create(**params)


def replay(root):
    status = read(root / "status.json")
    plan = read(root / "plan.json")
    require(
        __debug__
        and status["state"] == "reviewed"
        and status["plan"] == sha(root / "plan.json")
        and plan["induction"] == sha(Path(co.__file__)),
        "unsealed run or changed induction code",
    )
    xs, notes, pins = co.corpus()
    require(
        plan["inputs"] == pins
        and plan["public"] == sha(root / "public.json")
        and plan["sources"] == sha(root / "sources.json")
        and xs == read(root / "public.json")
        and plan["folds"] == co.folds(xs),
        "source mismatch",
    )
    verifier = Replay(root)

    def ask(system, data):
        return verifier.ask(system, data)

    proposals = {}
    for i, (held, examples) in enumerate(
        zip(plan["folds"], read(root / "sources.json"), strict=True)
    ):
        for e in examples:
            require(
                e == notes[e["i"]]
                and all(co.independent(xs[e["i"]], xs[j]) for j in held),
                "source overlaps target",
            )
        pending = sum(
            bool(co.scopes(e, xs, h))
            for e, h in zip(
                read(root / "sources.json")[i:], plan["folds"][i:], strict=True
            )
        )
        trace = co.discover(
            ask,
            xs,
            examples,
            held,
            can_revise=co.remaining(len(verifier.seen), pending),
        )
        file = root / f"fold{i}.json"
        require(
            trace == read(file) and status["decisions"][i] == sha(file),
            "decision mismatch",
        )
        proposals[i] = trace[-1]["proposal"] if trace[-1]["accepted"] else None
    require(
        len(verifier.seen) == read(root / "usage.json")["claims"] <= co.CAP,
        "unaccounted request",
    )
    return xs, proposals, plan["folds"]


def route(xs, proposals, buckets):
    owner = {j: i for i, held in enumerate(buckets) for j in held}
    tasks = []
    for x in xs:
        i = x["idx"]
        fold = owner[i]
        c = proposals[fold]
        active = c is not None and co.matches(x["stem"], c)
        msg = {"P": policy.add(x, None)}
        if active:
            msg["E"], msg["C"] = policy.matched(x, c)
            require(
                msg["E"] != msg["C"] and len(msg["E"]["ids"]) == len(msg["C"]["ids"]),
                "control mismatch",
            )
        else:
            msg.update(E=msg["P"], C=msg["P"])
        for m in msg.values():
            require(
                prompt(m["messages"]) == m["ids"] and len(m["ids"]) + 192 <= 32768,
                "token mismatch",
            )
        tasks.append({"idx": i, "fold": fold, "active": active, "prompts": msg})
    return tasks


def inputs(xs, tasks):
    data = rows(FIT)
    require(len(tasks) == len(data) == len(xs) == 128, "wrong panel")
    result = {a: [] for a in ARMS}
    for x, t, d in zip(xs, tasks, data, strict=True):
        require(
            d["public"] == x["public"]
            and x["ids"] == t["prompts"]["P"]["ids"]
            and d["id"].split("||")[0] == x["person"]
            and t["idx"] == x["idx"],
            "public mismatch",
        )
        for a in ARMS:
            result[a].append(
                {
                    "id": d["id"],
                    "prediction": d["prediction"],
                    "public": t["prompts"][a]["messages"],
                }
            )
    return result


def indices(tasks, smoke):
    if not smoke:
        return list(range(128))
    return sorted(range(128), key=lambda i: (not tasks[i]["active"], i))[:4]


def coverage(xs, tasks):
    """The existing value estimator cannot nominate any rule below three clusters."""
    return [
        len(
            {
                x["cluster"]
                for x, t in zip(xs, tasks, strict=True)
                if t["active"] and t["fold"] == fold
            }
        )
        for fold in range(co.FOLDS)
    ]


def package(out, root, tasks, data, smoke):
    d = out / "payload"
    d.mkdir(parents=True)
    require(sha(GPU) == GPU_SHA, "unknown worker")
    for f in (
        GPU,
        BUNDLE / "code.zip",
        PIN,
        Path(__file__).with_name("contrast_worker.py"),
    ):
        shutil.copyfile(f, d / f.name)
    which = indices(tasks, smoke)
    for a, name in ARMS.items():
        lines(d / (name + ".jsonl"), [data[a][i] for i in which])
    dump(
        d / "bind.json",
        {
            "sha": {p.name: sha(p) for p in d.iterdir()},
            "parent": BASE,
            "plan": sha(root / "plan.json"),
            "arm": "experience",
            "smoke": smoke,
            "index": which,
        },
    )


def verify(folder, root, tasks, data, smoke):
    payload = folder / "payload"
    cfg = read(payload / "bind.json")
    which = indices(tasks, smoke)
    require(
        cfg["parent"] == BASE
        and cfg["plan"] == sha(root / "plan.json")
        and cfg["index"] == which
        and cfg["smoke"] is smoke
        and cfg["arm"] == "experience",
        "binding mismatch",
    )
    for f in (
        GPU,
        BUNDLE / "code.zip",
        PIN,
        Path(__file__).with_name("contrast_worker.py"),
    ):
        require(
            sha(f) == sha(payload / f.name) == cfg["sha"][f.name], "worker mismatch"
        )
    result = folder / "result"
    done = read(result / "done.json")
    require(
        done["teacher"] == BASE
        and done["steps"] == 0
        and done["seed"] == 42
        and done["smoke"] is smoke
        and read(result / "verified_base.json")
        == {"bind": sha(payload / "bind.json"), "base": read(PIN)["base_revision"]},
        "wrong parent or settings",
    )
    replies = {}
    for a, name in ARMS.items():
        file = name + ".jsonl"
        require(
            sha(payload / file) == cfg["sha"][file]
            and rows(payload / file) == [data[a][i] for i in which],
            "unexpected input",
        )
        for i, r in zip(which, rows(result / file), strict=True):
            x = data[a][i]
            require(
                (r["id"], r["prediction"], r["prompt"])
                == (x["id"], x["prediction"], prompt(x["public"])),
                "pair changed",
            )
            require(
                len(r["tokens"]) <= 192
                and tokenizer().decode(r["tokens"], skip_special_tokens=True)
                == r["content"],
                "bad decode",
            )
            replies[a, i] = r["content"]
    if smoke:
        require(all(s.strip() for s in replies.values()), "empty smoke")
    return replies


def decide(xs, tasks, grades, risks):
    """A screen can only nominate for replication. Never authorize a weight change."""
    require(
        len(xs) == len(tasks) == 128
        and [x["idx"] for x in xs] == [t["idx"] for t in tasks] == list(range(128)),
        "denominator",
    )
    hit = [x for x, t in zip(xs, tasks, strict=True) if t["active"]]
    full = value.estimate(xs, grades, risks)
    report = {
        "all": full,
        "triggered": value.estimate(hit, grades, risks),
        "folds": [],
        "train": False,
    }
    for fold in range(co.FOLDS):
        subset = [
            x
            for x, t in zip(xs, tasks, strict=True)
            if t["active"] and t["fold"] == fold
        ]
        report["folds"].append(value.estimate(subset, grades, risks))
    report["replicate"] = [
        i
        for i, r in enumerate(report["folds"])
        if min(full["weight"], report["triggered"]["weight"], r["weight"]) > 0
    ]
    return report


def screen(out, xs, tasks, replies, judge):
    """Pass a scoped local grader. References never travel to the GPU or the proposer."""
    refs = {
        row["sample_id"]: row["teacher_privileged"]["gold_reference"]["content"]
        for row in rows(TRAIN)
    }
    grades = review.scores(
        judge, out, replies, {i: refs[d["id"]] for i, d in enumerate(rows(FIT))}
    )
    risks = {}
    for baseline in ("P", "C"):
        d = out / baseline
        d.mkdir()
        pair = {
            (a, i): replies[b, i]
            for a, b in (("P", baseline), ("E", "E"))
            for i in range(len(xs))
        }
        flags, detail = history_audit.compare(
            xs, pair, review.risks(judge, d, xs, pair)
        )
        dump(d / "audit.json", detail)
        for i, flag in flags.items():
            risks[i] = risks.get(i, False) or flag is not False
    for (a, i), s in replies.items():
        if not s.strip():
            risks[i] = True
        if not tasks[i]["active"] and s != replies["P", i]:
            risks[i] = True
    dump(out / "decision.json", decide(xs, tasks, grades, risks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--score",
        action="store_true",
        help="BUPT grading only after verified full return",
    )
    parser.add_argument(
        "--smoke",
        type=Path,
        help="verified technical folder, required to build full payload",
    )
    parser.add_argument(
        "--returned", type=Path, help="verify full results, export for local grading"
    )
    opt = parser.parse_args()
    if opt.score and not (opt.returned and opt.smoke):
        parser.error("--score requires --smoke and --returned")
    root, out = opt.root, opt.out
    xs, proposals, buckets = replay(root)
    tasks = route(xs, proposals, buckets)
    data = inputs(xs, tasks)
    out.mkdir(parents=True)
    dump(
        out / "routes.json",
        [{k: v for k, v in t.items() if k != "prompts"} for t in tasks],
    )
    n = sum(t["active"] for t in tasks)
    counts = coverage(xs, tasks)
    dump(
        out / "coverage.json",
        [
            {
                "idx": x["idx"],
                "q": x["q"],
                "cluster": x["cluster"],
                "fold": t["fold"],
                "active": t["active"],
                "tokens": {arm: len(p["ids"]) for arm, p in t["prompts"].items()},
            }
            for x, t in zip(xs, tasks, strict=True)
        ],
    )
    summary = {
        "panel": 128,
        "matched": n,
        "target_clusters": counts,
        "candidates": sum(c is not None for c in proposals.values()),
        "per_fold": [sum(tasks[i]["active"] for i in b) for b in buckets],
        "training_steps": 0,
        "api": 0,
        "parent": BASE,
        "source": sha(root / "status.json"),
        "code": sha(Path(__file__)),
    }
    if not n:
        summary["state"] = "no_matching_experience"
    elif max(counts) < 3:
        summary["state"] = "insufficient_stems"
    elif opt.returned:
        require(opt.smoke, "missing smoke")
        verify(opt.smoke, root, tasks, data, True)
        replies = verify(opt.returned, root, tasks, data, False)
        dump(
            out / "responses.json",
            [{"arm": a, "idx": i, "text": v} for (a, i), v in replies.items()],
        )
        summary["state"] = "awaiting_scores"
        if opt.score:
            from .mine import Scoped, usage

            limit = 5 * len(xs)
            dump(
                out / "plan.json",
                {**summary, "responses": sha(out / "responses.json"), "cap": limit},
            )
            judge = Scoped(
                out,
                "contrast",
                limit,
                f"bupt-contrast-{limit}-" + sha(out / "plan.json"),
            )
            try:
                screen(out, xs, tasks, replies, judge)
                summary.update(state="screened", api=usage(out)["claims"])
            finally:
                dump(out / "usage.json", usage(out))
    else:
        if opt.smoke:
            verify(opt.smoke, root, tasks, data, True)
        package(out, root, tasks, data, not opt.smoke)
        summary["state"] = "full_prepared" if opt.smoke else "smoke_prepared"
    dump(out / "receipt.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
