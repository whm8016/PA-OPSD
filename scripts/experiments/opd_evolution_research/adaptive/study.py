"""Stage boundaries for a source-replay study, and an opt-in fresh two-round controller."""

import re

from ..common import BASE
from ..endpoint import measure
from . import bridge, induction, mine, policy, review, selective
from .panel import RUN, dump, line, read, rows, sha


def combine(panels, role):
    return [x for r in (1, 2) for x in panels[f"r{r}_{role}"]]


def verified_candidates(source):
    receipt = read(source / "completed.json")
    parent = source / receipt["folder"]
    assert parent.resolve().parent == source.resolve()
    path = parent / "induction.json"
    assert sha(path) == receipt["sha"]
    assert sha(source / "cases.json") == read(source / "plan.json")["cases"]
    cases = read(source / "cases.json")
    assert cases == mine.reconstruct()
    data = read(path)
    accepted = []
    for c in data["eligible"]:
        d = parent / c["level"]
        candidate = read(d / "proposal.json")
        assert candidate == {k: v for k, v in c.items() if k not in ("level", "uid")}
        assert induction.check(candidate, c["level"], cases, accepted) is None
        assert induction.audit_reason(read(d / "evidence.json"), candidate, ()) is None
        assert (
            induction.audit_reason(
                read(d / "correction.json"), candidate, ("scope", "privacy")
            )
            is None
        )
        accepted.append(c)
    return accepted, receipt["sha"]


def prepare(root, source, code, pilot=False):
    assert __debug__
    panels, _ = mine.panels()
    pooled = bool(source)
    candidates = []
    proof = None
    if pooled:
        if not re.fullmatch("[a-z0-9_]+", source):
            raise ValueError("invalid source")
        candidates, proof = verified_candidates(RUN / source)
    assert not pilot or source
    schedule = selective.schedule(combine(panels, "gate"), candidates, pilot)
    caps = (
        {"screen": sum(s["cap"] for s in schedule), "learn": 36 * 6}
        if pooled
        else {"evolve": 2 * (24 + 9 + 3 * 24 * 4 + 18 * 6)}
    )
    for x in rows(mine.OLD / "samples.jsonl"):
        line(root / "samples.jsonl", x)
    assert sha(root / "samples.jsonl") == sha(mine.OLD / "samples.jsonl")
    gold = {
        x["sample_id"]: x["teacher_privileged"]["gold_reference"]["diagnosis"]
        for x in rows(BASE / "gold_split_20261120/development/train.jsonl")
    }
    diag = {
        k: measure([gold[x["id"]] for x in xs], [x["tags"][3] for x in xs])
        for k, xs in panels.items()
    }
    dump(
        root / "diagnosis.json",
        dict(scope="诊断单项离线复核，预测固定", api=0, panels=diag),
    )
    # Validate prompt length matching before any GPU allocation.
    for c, s in zip(candidates, schedule, strict=True):
        if not s["run"]:
            continue
        lengths = []
        for x in combine(panels, "gate"):
            if x["idx"] in s["matched"]:
                task = policy.pack(x, c, force=True)
                sizes = {a: len(v["ids"]) for a, v in task["prompts"].items()}
                assert sizes["E"] == sizes["C"] and max(sizes.values()) + 448 <= 4096
                lengths.append(dict(idx=x["idx"], sizes=sizes))
        dump(root / (c["level"] + "_lengths.json"), lengths)
    plan = dict(
        variant="pooled" if pooled else "fresh",
        source=source,
        source_receipt=proof,
        pilot=pilot,
        manifest=sha(root / "samples.jsonl"),
        origin=bridge.origin(),
        code=code,
        candidates=candidates,
        schedule=schedule,
        caps=caps,
        upstream=review.deck.UPSTREAM,
        provider=review.deck.GATEWAY,
        model=review.deck.MODEL,
        grader=review.deck.GRADER,
        seed=42,
        batch=4,
        lr=5e-5,
        train_cap=224,
        reply_cap=448,
        rule="predefined history strata, >=3 distinct stems, positive paired and leave-one-stem-out vs P,C, no new risk, weight m/(1+m), argmax per learner",
        objective="forward KL on same student prefix, teacher probability mixture public and private. E and C matched. U weight one.",
        confirmation="No hints on P,E,C,U. E vs P,C lower 98.75% bounds above zero, hit and nonhit checks, safety veto. U exploratory.",
        api=0,
        updates=0,
    )
    dump(root / "plan.json", plan)
    return dict(
        status="prepared", plan=sha(root / "plan.json"), caps=caps, api=0, updates=0
    )


def execute(root, out, panels, refs, gpu, opt):
    stage = opt.command
    plan = read(root / "plan.json")
    parent = bridge.origin()
    judge = None
    if stage != "forward":
        cap = plan["caps"][stage]
        if not cap:
            raise ValueError("no eligible task")
        folder = root / stage
        folder.mkdir(exist_ok=True)
        # Stage-specific ledgers. The authorization binds both the stage and the immutable plan.
        import shutil

        if not (folder / "plan.json").exists():
            shutil.copyfile(root / "plan.json", folder / "plan.json")
        assert sha(folder / "plan.json") == sha(root / "plan.json")
        judge = mine.Scoped(folder, stage, cap, opt.authorize)
        dump(
            out / "authorization.json",
            dict(stage=stage, cap=cap, plan=sha(root / "plan.json")),
        )
    if stage == "evolve":
        receipt = selective.cycles(out, panels, refs, gpu, judge)
        result = dict(accepted=receipt["accepted"], trained=receipt["trained"])
    elif stage in ("forward", "screen"):

        def replay(name, tasks, jobs):
            return bridge.verify(root / name, tasks, jobs)

        assert (
            selective.schedule(
                combine(panels, "gate"), plan["candidates"], plan["pilot"]
            )
            == plan["schedule"]
        )
        bank = selective.fast(
            out,
            combine(panels, "gate"),
            refs,
            plan["candidates"],
            replay if stage == "screen" else gpu,
            judge,
            parent,
            "pool_",
            plan["pilot"],
        )
        result = dict(updates=0)
        if stage == "screen":
            result.update(
                bank=sha(out / "bank.json"),
                positive=sum(len(rep["positive"]) for c, rep in bank),
            )
    elif stage == "learn":
        receipt = read(root / "screen_done.json")
        bankfile = root / receipt["attempt"] / "bank.json"
        assert receipt["bank"] == sha(bankfile)
        event = selective.slow(
            out,
            combine(panels, "learn"),
            combine(panels, "confirm"),
            refs,
            read(bankfile),
            gpu,
            judge,
            parent,
            "pool_",
        )
        result = dict(
            inherited=event["inherited"],
            updates=event["updates"],
            reason=event["reason"],
        )
    else:
        raise ValueError(stage)
    result.update(
        stage=stage,
        attempt=out.name,
        api=0 if not judge else len(list(judge.path.glob("*.claim"))),
    )
    if judge:
        result["accounting"] = mine.usage(root / stage)
    dump(root / (stage + "_done.json"), result)
    return result


def check_stage(root, stage):
    plan = read(root / "plan.json")
    if stage == "probe":
        return
    allowed = (
        ["forward", "screen", "learn"]
        if plan.get("variant") == "pooled"
        else ["evolve"]
        if plan.get("variant") == "fresh"
        else ["run"]
    )
    if stage not in allowed or (root / (stage + "_done.json")).exists():
        raise ValueError("wrong variant or completed stage")
    if stage in ("forward", "screen") and not plan["caps"]["screen"]:
        raise ValueError("no eligible gate")
    if stage == "screen":
        assert (root / "forward_done.json").exists()
    if stage == "learn":
        assert read(root / "screen_done.json")["positive"]
    if stage != "screen":
        assert (root / "probe/returned.json").exists()
