"""Mine only on-policy training rows. Never feed the development answers back into training."""

import statistics

from ..dk_teacher128.inputs import validate
from . import ARMS, OLD, R, dump, lines, qid, read, rows, sha
from .history import archive, counts, examine


def run(folder):
    pair = read(R / "formal_pair.json")
    assert pair["matched"]
    train = archive(False)
    source = rows(OLD / "feedback_source.jsonl")
    draft = rows(OLD / "draft.jsonl")
    rollout = {}
    for arm, job in pair["tags"].items():
        p = R / job / "result/rollouts.jsonl"
        assert (
            sha(p) == read(R / job / "returned.json")["files"]["result/rollouts.jsonl"]
        )
        rollout[arm] = rows(p)
    details = []
    earlier = read(OLD / "evolution_candidates.json")
    for i, ((x, ev), v, t) in enumerate(zip(train, source, draft, strict=True)):
        assert x["id"] == v["id"] == t["id"]
        if v["used"]:
            assert validate(v["text"], t["content"])
        rec = dict(
            i=i + 1, q=qid(x), id=x["id"], step=i // 4 + 1, prior_review=v["used"]
        )
        for k in ARMS:
            y = rollout[k][i]
            assert y["id"] == x["id"]
            text = (
                y["response"].removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
            )
            rec[k] = examine(x, ev, text)
            rec[k]["old_quote"] = v["used"] and validate(v["text"], text)
            rec[k]["first8_share"] = sum(y["kl_gradient"][:8]) / sum(y["kl_gradient"])
            rec[k]["target_tokens"] = len(y["gold"])
            rec[k]["online_tokens"] = len(y["tokens"])
            rec[k]["ce_loss"] = y["ce"] * 2
            rec[k]["kl_loss"] = y["kl"]
        details.append(rec)
    assert len(details) == 128 and sum(x["prior_review"] for x in details) == 74
    report = {}
    for k in ARMS:
        vals = [x[k] for x in details]
        report[k] = dict(
            counts(vals),
            original_quote=sum(x["old_quote"] for x in vals),
            mean_first8_share=statistics.mean(x["first8_share"] for x in vals),
            ce=sum(x["target_tokens"] for x in vals),
            kl=sum(x["online_tokens"] for x in vals),
        )
    out = R / folder
    out.mkdir()
    lines(out / "observations.jsonl", details)
    dump(
        out / "summary.json",
        dict(
            n=len(details),
            prior=74,
            counts=report,
            source=sha(out / "observations.jsonl"),
            previous=sha(OLD / "evolution_candidates.json"),
            updates=0,
            dev_answers_used=False,
            api=0,
        ),
    )
    # Record the literal supporting spans, not just a scalar risk flag.
    issues = []
    for i, x in enumerate(details):
        for arm in ARMS:
            yy = x[arm]
            if yy["outside"] or yy["praise_candidates"]:
                issues.append(
                    dict(
                        i=i + 1,
                        q=x["q"],
                        step=x["step"],
                        arm=arm,
                        candidacy="training_only",
                        unsupported_ids=yy["outside"],
                        never_in_full=yy["never"],
                        wrong_id_and_praise=yy["praise_candidates"],
                        prompt=train[i][0]["public"],
                        text=rollout[arm][i]["response"],
                        reference=earlier[0]["rule"],
                    )
                )
    lines(out / "training_checks.jsonl", issues)
    candidate = dict(
        reference=earlier[0],
        new_rows={k: [x["i"] for x in issues if x["arm"] == k] for k in ARMS},
        hard_rule="题号不在可见记录时不点名该题。找不到记录时，请学生回想，不替学生断言。",
        soft_check="只发现错误记录时，逐句核对是否真的把错误说成做对，不能只凭同段出现肯定词就判错。",
        verify="保留同量成功样本，另选未用于归纳的题，检验有效引用、无据断言与教学质量。移除提示后再验证。",
        eligible_for_inheritance=False,
    )
    dump(out / "candidate.json", candidate)
    print(report)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
