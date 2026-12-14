import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.experiments.teacher_team import compare_evidence
from scripts.experiments.teacher_team import evidence_protocol as e

EVENTS = [
    "[17] 题面\n时间: 2021-01-01\n结果: 正确",
    "[17] 题面\n时间: 2021-01-02\n结果: 错误",
]
REQUEST = {
    "messages": [
        {
            "role": "system",
            "content": "definitions\n### TASKS\nofficial output contract",
        },
        {
            "role": "user",
            "content": "### INTERACTION HISTORY\n"
            + "\n\n".join(EVENTS)
            + "\n\n### CURRENT QUESTION\nexample",
        },
    ],
    "model": e.archive.BASE_NAME,
    "temperature": 0,
    "max_completion_tokens": 3000,
}
FIRST, SECOND = e.archive.LABELS[:2]


def draft(pos=1):
    return {
        "first": FIRST,
        "alternative": SECOND,
        "distinction": "unique-marker",
        "refs": [
            {
                "pos": pos,
                "qid": "17",
                "time": f"2021-01-0{pos}",
                "result": "正确" if pos == 1 else "错误",
                "supports": FIRST,
                "claim": "比较成功轨迹",
            }
        ],
    }


def answer(text):
    return SimpleNamespace(
        model=e.archive.BASE_NAME,
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")
        ],
        usage=None,
    )


class EvidenceTests(unittest.TestCase):
    def test_new_verified_event_uses_the_verified_claim_when_position_repeats(self):
        valid = draft()["refs"][0]
        invalid = dict(valid, time="2022-01-01", claim="wrong event")
        proposal = dict(draft(), refs=[invalid, valid])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            e.archive.write_rows(
                path,
                [
                    {
                        "key": "k",
                        "attempt": "x",
                        "stage": 3,
                        "text": "done",
                        "request_sent": True,
                        "started_at": 0,
                        "seconds": 1,
                        "draft_pair": [None, proposal],
                        "fact_checks": [
                            [],
                            [e.check_ref(r, EVENTS) for r in proposal["refs"]],
                        ],
                    }
                ],
            )
            pred = {"k": {"diagnosis": FIRST}}
            _, _, blind = compare_evidence.mechanism(
                path,
                pred,
                pred,
                {"k": {"question_info": "q", "history_info": EVENTS}},
                "independent",
            )
            self.assertEqual([r["claim"] for r in blind], [valid["claim"]])

    def test_validation_and_repeated_question(self):
        for raw in (
            None,
            "",
            "[]",
            '{"first": []}',
            json.dumps(dict(draft(), alternative=FIRST)),
            json.dumps(draft(True)),
        ):
            self.assertIsNone(e.parse_draft(raw))
        ref = e.parse_draft(json.dumps(draft(2)))["refs"][0]
        self.assertEqual(e.check_ref(ref, EVENTS)["status"], "verified")
        for change, status in (
            ({"pos": 1}, "conflict"),
            ({"pos": 0}, "out_of_range"),
            ({"time": "bad"}, "conflict"),
        ):
            self.assertEqual(e.check_ref(dict(ref, **change), EVENTS)["status"], status)
        self.assertEqual(
            e.check_ref(dict(ref, pos=1), ["题面"])["status"], "unverifiable"
        )
        with self.assertRaises(ValueError):
            e.indexed_prompt(REQUEST["messages"][1]["content"], list(reversed(EVENTS)))

    def test_causality_replay_and_cost(self):
        pair_maps = {}
        for mode in e.MODES:
            records, verdicts = [], []
            barrier = Barrier(2, timeout=10)

            def create(mode=mode, barrier=barrier, verdicts=verdicts, **kw):
                system, user = [m["content"] for m in kw["messages"]]
                if kw["max_completion_tokens"] == 3000:
                    self.assertEqual(system, REQUEST["messages"][0]["content"])
                    verdicts.append(json.loads(user.split(e.VERDICT + "\n")[1]))
                    return answer("raw")
                self.assertNotIn("official output contract", system)
                i = 0 if e.DIRECTIONS[0] in user else 1
                self.assertEqual(
                    "unique-marker" in user, mode == "sequential" and i == 1
                )
                if mode == "independent":
                    barrier.wait()
                return answer(json.dumps(draft(i + 1)))

            e.generate(
                REQUEST, create, "k", EVENTS, mode, True, records.append, pair_maps
            )
            pair_maps["k"] = records[-1]["draft_pair"]
            self.assertEqual(len(records), 1 if mode == "replay" else 3)
            self.assertEqual(verdicts[0][0]["draft"], draft(2))
            self.assertEqual("checks" in verdicts[0][0], mode != "replay")
            if mode != "replay":
                self.assertNotIn("source", verdicts[0][0]["checks"][0])
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "trace"
                e.archive.write_rows(path, records)
                counts, _, blind = compare_evidence.mechanism(
                    path,
                    {"k": {"diagnosis": FIRST}},
                    {"k": {"diagnosis": FIRST}},
                    {"k": {"history_info": EVENTS, "question_info": "problem"}},
                    mode,
                )
                self.assertEqual(
                    (
                        counts["model_calls"],
                        counts["B_new_verified"],
                        counts["missing_prompt_tokens"],
                    ),
                    (len(records), 1, len(records)),
                )
                self.assertFalse({"arm", "gold"} & blind[0].keys())

    def test_failed_proposals_fallback_and_length_boundary(self):
        records = []
        create = Mock(side_effect=[answer("bad"), answer("bad"), answer("official")])
        e.generate(REQUEST, create, "k", EVENTS, "sequential", False, records.append)
        self.assertEqual(create.call_args.kwargs, REQUEST)
        self.assertEqual(records[-1]["usable_drafts"], 0)
        create.reset_mock()
        records.clear()
        with self.assertRaisesRegex(ValueError, "context budget"):
            e.generate(
                REQUEST,
                create,
                "k",
                EVENTS,
                "sequential",
                False,
                records.append,
                measure=lambda _: 32768,
            )
        create.assert_not_called()
        self.assertFalse(records[0]["request_sent"])

    def test_official_retry_and_missing_trace_on_real_train_item(self):
        root = e.archive.ROOT
        bundle = (
            root
            / "outputs/pa_opsd/longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
        )
        if not (bundle / "manifest.json").exists():
            self.skipTest("Frozen local LongTutor bundle is unavailable")
        team = compare_evidence.team
        official = e.archive.load_upstream(bundle)
        inputs, annotations, _ = team.samples(
            bundle, team.protocol.dev_inputs(bundle), True
        )
        row, annotation = (
            inputs[0],
            next(
                r for r in annotations if r["_key"] == official._sample_key(inputs[0])
            ),
        )
        key = annotation["_key"]
        query = {
            "_key": key,
            "memory": [{"query": q["query"]} for q in annotation["memory"]],
        }
        verdict = json.dumps(
            {
                "memory": [],
                "diagnosis": FIRST,
                "strategy": official.strategy_MAP[FIRST],
                "reason": "r",
                "content": "t",
            }
        )
        replies = iter(("{}", verdict))
        records = []
        cfg = SimpleNamespace(
            model=e.archive.BASE_NAME,
            temperature=0,
            max_completion_tokens=3000,
            debug=False,
        )

        def complete(**kw):
            def create(**args):
                return answer(
                    next(replies)
                    if args["max_completion_tokens"] == 3000
                    else json.dumps(dict(draft(), refs=[]))
                )

            return (
                e.generate(
                    kw,
                    create,
                    key,
                    row["history_info"][-200:],
                    "sequential",
                    False,
                    records.append,
                )
                .choices[0]
                .message.content
            )

        with patch.object(official, "chat_completion_with_retry", side_effect=complete):
            pred = official.process_one_sample(cfg, row, query)
        self.assertEqual(len(records), 6)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            for events, valid in (
                (records, True),
                (records[1:], False),
                (records[:-1], False),
            ):
                e.archive.write_rows(path, events)
                args = (
                    path,
                    {key: pred},
                    {key: row},
                    {key: query},
                    official,
                    "sequential",
                )
                if valid:
                    self.assertEqual(len(e.validate_trace(*args)[key]), 2)
                else:
                    with self.assertRaises(ValueError):
                        e.validate_trace(*args)
