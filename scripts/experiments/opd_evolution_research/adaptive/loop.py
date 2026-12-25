"""Two disjoint rounds. The updated policy, not a cached draft, supplies the next failures."""

from .bridge import job, origin
from .panel import dump
from .policy import decision, hit, pack
from .review import propose, risks, scores


def readjobs(parent):
    return {"P": job(parent)}


def generate(gpu, name, tasks, jobs):
    ans, models = gpu(name, tasks, jobs)
    assert not models and set(ans) == {(a, v["idx"]) for v in tasks for a in jobs}
    return ans


def cycle(path, panels, refs, gpu, judge):
    parent = origin()
    first = None
    fixed = None
    history = []
    memory = []
    for r in (1, 2):
        key = f"r{r}_"
        dst = path / (key + "review")
        dst.mkdir()
        src, gate, learn, test = [
            panels[key + k] for k in ("source", "gate", "learn", "confirm")
        ]
        event = dict(round=r, parent=parent, inherited=False, updates=0)

        def evaluate(xs, pred, sub, slow=False):
            folder = dst / sub
            folder.mkdir()
            g = scores(judge, folder, pred, refs)
            if sub == "source":
                return g
            problems = risks(judge, folder, xs, pred)
            result = decision(xs, g, c, problems, slow)
            dump(folder / "decision.json", result)
            return result

        def save(reason):
            event.update(reason=reason, next=parent)
            history.append(event)
            dump(dst / "outcome.json", event)

        a = generate(gpu, key + "source", [pack(x) for x in src], readjobs(parent))
        g = evaluate(src, a, "source")
        if not all(g.values()):
            save("missing_source_grade")
            continue
        c, reason = propose(judge, dst, src, a, g, memory)
        if not c:
            save(reason)
            continue
        event["candidate"] = c
        memory.append(c)
        try:
            pack(gate[0], c, force=True)
        except ValueError:
            save("no_length_matched_control")
            continue
        # Direct application on the entire cross-question panel. Routed counterfactual
        # copies P for exact no-op misses. No grade is available to the router.
        trial = generate(
            gpu,
            key + "gate",
            [pack(x, c, force=True) for x in gate],
            dict(P=job(parent), E=job(parent, "E"), C=job(parent, "C")),
        )
        fast = evaluate(gate, trial, "gate")
        event["gate"] = fast
        if not fast["pass_gate"]:
            save("gate_" + fast["reason"])
            continue
        chosen = [x for x in learn if hit(x, c)]
        chosen = chosen[: len(chosen) // 4 * 4]
        if len({x["cluster"] for x in chosen}) < 3:
            save("not_enough_training_stems")
            continue
        tasks = [pack(x, c, first, train=True) for x in chosen]
        jobs = dict(E=job(parent, train=True), C=job(parent, train=True))
        # F is a shadow branch only. A rejected child may not become any arm's new parent.
        if first:
            jobs["F"] = job(parent, train=True)
        # Short runs are isolated and discarded. Formal training restarts from each signed origin.
        _, smoke = gpu(key + "short", tasks[:4], jobs, "short")
        assert set(smoke) == set(jobs)
        _, models = gpu(key + "fit", tasks, jobs, "formal")
        assert set(models) == set(jobs)
        event.update(
            updates=len(tasks) // 4 * len(jobs),
            short_updates=len(jobs),
            learn=[v["idx"] for v in tasks],
            models=models,
        )
        checks = dict(
            P=job(parent), B=job(parent, "E"), E=job(models["E"]), C=job(models["C"])
        )
        if first:
            fixed = models["F"]
            checks["F"] = job(fixed)
        else:
            first = c
            fixed = models["E"]
        pred = generate(gpu, key + "confirm", [pack(x, c) for x in test], checks)
        # B alone sees routed experience. P,C,E,F see identical public tokens.
        slow = evaluate(test, pred, "confirm", True)
        event.update(confirmation=slow, inherited=slow["inherited"])
        if slow["inherited"]:
            parent = models["E"]
        if "F" not in models and not slow["inherited"]:
            fixed = None
        save("confirm_" + slow["reason"])
    summary = dict(
        history=history,
        incumbent=parent,
        fixed_comparator=fixed,
        trained=sum(bool(t["updates"]) for t in history),
        accepted=sum(t["inherited"] for t in history),
    )
    dump(path / "lineage.json", summary)
    return summary
