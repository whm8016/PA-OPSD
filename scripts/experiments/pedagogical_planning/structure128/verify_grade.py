"""Reconstruct the official rows from archived calls with all network transport disabled."""

import sys, shutil, traceback
from collections import Counter
from .build import ROOT, ARCH, official, load, save
from .judge import digest
from .score import unique


def verify(out):
    official()
    import compute_ai_tutor_eval_metrics as m
    import openai_helper as h

    h._get_openai_client = lambda *_: (_ for _ in ()).throw(AssertionError("no client"))
    ledger = ROOT / "attempts"
    j = ROOT / "judge01"
    plan = load(j / "plan.json")
    g = unique(ARCH / "gold.jsonl")
    pred = unique(ROOT / "official01/result/pred.jsonl")
    real = unique(j / "official.metrics.jsonl")
    assert set(g) == set(real) == set(pred) and len(g) == 140
    commands = plan["requests"]
    codes = Counter()
    errors = Counter()
    cfg = m.GradeConfig(plan["model"], 0, 2500, 1, False)
    seen = set()
    for k, v in pred.items():
        ids = iter([i for i, r in enumerate(commands) if r["key"] == k])

        def offline(**kw):
            i = next(ids)
            assert digest(kw["messages"]) == commands[i]["hash"] and i not in seen
            seen.add(i)
            folder = ledger / f"{i:03}"
            task = commands[i]["task"]
            if folder.with_suffix(".failed").exists():
                code = load(folder.with_suffix(".failed"))["status"]
                codes[str(code)] += 1
                errors[task] += 1
                raise RuntimeError("request failed")
            res = load(folder.with_suffix(".json"))
            text = res["choices"][0]["message"]["content"]
            try:
                parsed = h.extract_json(text)
            except Exception:
                parsed = {}
            if task != "content" and (
                not isinstance(parsed, dict)
                or not isinstance(parsed.get("match"), bool)
            ):
                errors[task] += 1
            return text

        m.chat_completion_with_retry = offline
        expected = m._process_one_sample(key=k, pred=v, gold=g[k], grade_cfg=cfg)
        assert next(ids, None) is None
        for field in [
            "memory_correct",
            "diagnosis_correct",
            "diagnosis_gold",
            "diagnosis_pred",
            "content_scores",
            "rouge_l",
        ]:
            assert expected[field] == real[k][field], (k, field)
    assert len(seen) == len(commands)
    miss = sum(n for t, n in errors.items() if t.startswith("TASK:memory"))
    score = load(j / "summary.json")
    bounds = dict(
        memory=[score["memory"]["correct"], score["memory"]["correct"] + miss],
        diagnosis=[
            score["diagnosis"]["correct"],
            score["diagnosis"]["correct"] + errors["TASK:diagnosis"],
        ],
    )
    info = dict(
        requests=len(seen),
        calls=Counter(v["task"] for v in commands),
        transport=codes,
        uncertain=errors,
        content_missing=140 - score["content"]["scored"],
        sensitivity=bounds,
        verified=140,
        added_calls=0,
    )
    print(info)
    save(out / "verified.json", info)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        verify(out)
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
