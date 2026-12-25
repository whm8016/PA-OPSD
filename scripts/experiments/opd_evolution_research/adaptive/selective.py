"""Public applicability -> paired gate -> fixed mixture -> independent no-retrieval evaluation."""

from collections import defaultdict

from .. import history_audit
from ..common import hashstr
from . import policy, review, value
from .bridge import job, origin
from .induction import applies
from .loop import generate
from .panel import dump


def coverage(xs, c):
    cells = defaultdict(list)
    for x in xs:
        if applies(x, c):
            cells[value.stratum(x)].append(x)
    return {
        k: dict(n=len(v), clusters=len({x["cluster"] for x in v}))
        for k, v in cells.items()
    }


def schedule(xs, candidates, pilot=False):
    plan = []
    for c in candidates:
        cells = coverage(xs, c)
        run = any(v["clusters"] >= 3 for v in cells.values())
        ids = [x["idx"] for x in xs if applies(x, c)]
        if pilot:
            # One student per distinct stem per state. Lock IDs before any generation.
            ids = []
            for cell, stats in sorted(cells.items()):
                if stats["clusters"] < 3:
                    continue
                seen = set()
                for x in sorted(xs, key=lambda x: hashstr("gate42:" + x["id"])):
                    if (
                        value.stratum(x) != cell
                        or x["cluster"] in seen
                        or not applies(x, c)
                    ):
                        continue
                    ids.append(x["idx"])
                    seen.add(x["cluster"])
                    if len(seen) == 4:
                        break
        plan.append(
            dict(
                uid=c["uid"],
                level=c["level"],
                coverage=cells,
                pilot=pilot,
                matched=ids,
                run=run,
                cap=4 * len(ids) if run else 0,
            )
        )
    return plan


def fast(out, xs, refs, candidates, gpu, judge, parent, prefix, pilot=False):
    bank = []
    for c, stage in zip(candidates, schedule(xs, candidates, pilot), strict=True):
        d = out / c["uid"]
        d.mkdir()
        dump(d / "schedule.json", stage)
        if not stage["run"]:
            dump(d / "decision.json", dict(reason="insufficient_stems", eligible=False))
            continue
        hit = [x for x in xs if x["idx"] in stage["matched"]]
        tasks = [policy.pack(x, c, force=True) for x in hit]
        jobs = {a: job(parent, a) for a in "PEC"}
        replies = generate(gpu, prefix + "gate_" + c["level"], tasks, jobs)
        if judge is None:
            dump(
                d / "forward.json",
                dict(samples=len(hit), responses=len(replies), api=0, updates=0),
            )
            continue
        grades = review.scores(judge, d, replies, refs)
        risk = review.risks(judge, d, hit, replies)
        risk, detail = history_audit.compare(hit, replies, risk)
        dump(d / "history_risk.json", detail)
        report = value.evaluate(hit, c, grades, risk)
        report.update(pool=len(xs), pilot=pilot, coverage=stage["coverage"])
        dump(d / "decision.json", report)
        bank.append((c, report))
    if judge is not None:
        dump(out / "bank.json", bank)
    return bank


def routes(xs, bank):
    result = []
    for x in xs:
        w, c = value.choose(x, bank)
        result.append(
            dict(
                idx=x["idx"],
                cluster=x["cluster"],
                stratum=value.stratum(x),
                uid=c["uid"] if c else None,
                weight=w,
            )
        )
    return result


def confirm(xs, grades, bank, risks):
    # Existing, conservative confirmation rule. Tags here express the already locked route.
    assert set(grades) == {(a, x["idx"]) for a in "PBECU" for x in xs}
    tagged = [
        dict(x, tags=["selected"] if value.choose(x, bank)[1] else []) for x in xs
    ]
    g = {k: s if value.valid(s) else None for k, s in grades.items()}
    result = policy.decision(tagged, g, {"trigger": "selected"}, risks, True)
    result["weights_helped"] = False
    if "paired" in result:
        result["weights_helped"] = bool(
            result["inherited"] and result["paired"]["all"]["U"]["low"] > 0
        )
    return result


def slow(out, learn, test, refs, bank, gpu, judge, parent, prefix):
    assert not {x["cluster"] for x in learn} & {x["cluster"] for x in test}
    chosen = value.select(learn, bank)
    event = dict(parent=parent, next=parent, updates=0, inherited=False)
    dump(
        out / "routes.json",
        dict(
            train=routes(learn, bank),
            confirm=routes(test, bank),
            chosen=[x["idx"] for x in chosen],
        ),
    )

    def save(reason):
        event["reason"] = reason
        dump(out / "outcome.json", event)
        return event

    if len({x["cluster"] for x in chosen}) < 3:
        return save("insufficient_train_coverage")
    if len({x["cluster"] for x in test if value.choose(x, bank)[1]}) < 3:
        return save("insufficient_confirmation_coverage")
    tasks = [value.task(x, bank, True) for x in chosen]
    test_tasks = [value.task(x, bank) for x in test]
    jobs = {a: job(parent, train=True) for a in "ECU"}
    # U uses the same examples and reminders, with weight one. C shares the E weights.
    _, pilot = gpu(prefix + "short", tasks[:4], jobs, "short")
    assert set(pilot) == set(jobs)
    _, models = gpu(prefix + "fit", tasks, jobs, "formal")
    assert set(models) == set(jobs)
    event.update(
        short_updates=len(jobs), updates=len(tasks) // 4 * len(jobs), models=models
    )
    checks = {
        "P": job(parent),
        "B": job(parent, "E"),
        **{a: job(models[a]) for a in jobs},
    }
    answers = generate(gpu, prefix + "confirm", test_tasks, checks)
    scores = review.scores(judge, out, answers, refs)
    issues = review.risks(judge, out, test, answers)
    issues, detail = history_audit.compare(test, answers, issues)
    dump(out / "history_risk.json", detail)
    verdict = confirm(test, scores, bank, issues)
    event.update(confirmation=verdict, inherited=verdict["inherited"])
    if verdict["inherited"]:
        event["next"] = models["E"]
    return save(verdict["reason"])


def cycles(out, panels, refs, gpu, judge):
    """Fresh two-round mode. Do not mix its data with the pooled replay experiment."""
    from .induction import enrich, induce

    parent = origin()
    history = []
    previous = []
    for r in (1, 2):
        key = f"r{r}_"
        d = out / key
        d.mkdir()
        src, gate, learn, test = (
            [enrich(x) for x in panels[key + k]]
            for k in ("source", "gate", "learn", "confirm")
        )
        answers = generate(
            gpu, key + "source", [policy.pack(x) for x in src], {"P": job(parent)}
        )
        g = review.scores(judge, d, answers, refs)
        if not all(value.valid(s) for s in g.values()):
            raise RuntimeError("incomplete source grades")
        lookup = {x["idx"]: x for x in src}
        cases = [
            dict(f, **{k: lookup[f["idx"]][k] for k in ("family", "topics", "cluster")})
            for f in policy.failures(src, answers, g)
        ]
        dump(d / "cases.json", cases)
        candidates = (
            induce(judge, d, cases, previous)["eligible"] if len(cases) >= 3 else []
        )
        previous.extend(candidates)
        bank = fast(d, gate, refs, candidates, gpu, judge, parent, key)
        result = d / "slow"
        result.mkdir()
        event = slow(result, learn, test, refs, bank, gpu, judge, parent, key)
        history.append(event)
        parent = event["next"]
    lineage = dict(
        history=history,
        incumbent=parent,
        accepted=sum(x["inherited"] for x in history),
        trained=sum(bool(x["updates"]) for x in history),
    )
    dump(out / "lineage.json", lineage)
    return lineage
