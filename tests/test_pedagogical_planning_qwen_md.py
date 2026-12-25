from scripts.experiments.pedagogical_planning.qwen_md.prepare import (
    evidence,
    targets,
    TOK,
    LABELS,
)
from scripts.experiments.pedagogical_planning.qwen_md.job import target
from scripts.experiments.pedagogical_planning.qwen_md.review import assess, summary
from tokenizers import Tokenizer


def test_equal_time_omitted_and_no_same_question():
    def event(q, t):
        return dict(
            q=q, time="2021-01-01T00:00:00." + t, body="题面" + q, tags=["面积"], ok=0
        )

    h = [event("12", "100"), event("19", "105"), event("13", "120"), event("19", "120")]
    s = dict(
        prefix_size=2,
        evidence=[
            dict(pos=j + 1, q=e["q"], t=e["time"], correct=0, relations=[])
            for j, e in enumerate(h[:2])
        ],
        channels={
            k: dict(n_events=0)
            for k in (
                "overall",
                "recent3",
                "same_question",
                "same_cluster",
                "full_path",
                "subject_path",
                "operation",
                "same_condition_role",
                "different_condition",
                "different_role",
                "strict_transfer",
            )
        },
    )
    prompts, choices = evidence(h, s)
    assert [x["q"] for x in choices] == ["12"] and "题面13" not in prompts["state"]
    assert prompts["state"].startswith(prompts["raw"])


def test_step_is_not_a_transfer_and_errors_are_not_successes():
    slots = [dict(q="2", ok=0, pos=1, code="A"), dict(q="3", ok=0, pos=2, code="B")]
    sel = dict(current="4", eligible=[], other_outcomes=["2", "3"])
    assert targets(slots, sel, {("4", "2"): "步骤", ("4", "3"): "同构"}) == [
        "B 同构 错"
    ]


def test_field_positions_eos():
    tok = Tokenizer.from_file(str(TOK))
    for k in ("state", "memory"):
        y = target(
            tok,
            dict(
                memory=["Unknown", "第二项", '第"三"项'],
                diagnosis=LABELS[3],
                valid=["B 同构 错"],
            ),
            k,
        )
        assert y["tokens"][-1] == 151645 and y["fields"][y["mask"][-1]] == "format"
        assert abs(sum(y["weights"].values()) - 1) < 1e-8
        if k == "state":
            assert (
                tok.decode([v for v, m in zip(y["tokens"], y["mask"]) if m == 1])
                == LABELS[3]
            )


def test_invalid_stays_in_denominator():
    ref = dict(
        split="hold",
        cluster="z",
        diagnosis=LABELS[3],
        valid=["A 变式 错"],
        slots=[dict(code="A", ok=0)],
    )
    a = [
        assess(ref, dict(task="raw", step=0, i=1, ended=True, text=t))
        for t in ["", "A 变式 对\nTransfer Deficit"]
    ]
    r = summary(a)
    assert (
        r["matrix"][3] == [0, 0, 0, 1, 1]
        and r["facts"] == r["recovered"] == 0
        and r["n"] == 2
    )


def test_gated_label_has_one_step_for_both_choices():
    tok = Tokenizer.from_file(str(TOK))
    for v in [[], ["B 变式 对"]]:
        ref = dict(
            split="hold",
            cluster="z",
            diagnosis=LABELS[3],
            valid=v,
            slots=[dict(code="B", ok=1)],
        )
        y = target(tok, ref, "state", True)
        assert (
            y["mask"].count(0) == 1
            and y["mask"][0] == 0
            and y["weights"]["available"] == 0.19
        )
        assert abs(sum(y["weights"].values()) - 1) < 1e-8
        t = tok.decode(y["tokens"][:-1])
        assert assess(ref, dict(task="state", step=1, i=1, ended=True, text=t), True)[
            "reviewed"
        ]
        z = dict(
            task="state", step=1, i=1, ended=True, text="有\n跳过\nTransfer Deficit"
        )
        assert not assess(ref, z, True)["valid"]
