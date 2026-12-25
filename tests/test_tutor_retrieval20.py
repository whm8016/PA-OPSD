"""Read-only regression tests against the frozen fit/dev rankings and existing retrieval."""

import json
import unittest
from dataclasses import fields as slots
from datetime import UTC, datetime, timedelta

from scripts.experiments.dk_teacher128 import read, rows
from scripts.experiments.opd_evolver.method_retrieval import ranked
from scripts.experiments.tutor_retrieval20 import METHODS, ROOT, SPLITS
from scripts.experiments.tutor_retrieval20.__main__ import stage, verify
from scripts.experiments.tutor_retrieval20.ranking import (
    Item,
    eligible,
    form_relation,
    load_projected,
    project,
    public_history,
)
from scripts.experiments.tutor_retrieval20.scoring import hit, near_summary, summaries


class RetrievalCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verify(ROOT / "rank01")
        cls.scores = {
            split: rows(ROOT / "score01" / (split + ".jsonl")) for split in SPLITS
        }

    def test_narrow_input(self):
        self.assertEqual([x.name for x in slots(Item)], ["q", "when", "pos", "body"])
        for tag, first, original, sep in [
            ("messages", "sample_id", True, "\n\n### MEMORY QUERIES"),
            ("public", "id", False, "\n预测诊断"),
        ]:

            def inp(label, tag=tag, first=first, sep=sep, original=original):
                row = {
                    first: "abc",
                    tag: [
                        {"role": "system", "content": "test"},
                        {"role": "user", "content": "question" + sep + label},
                        {"role": "assistant", "content": label},
                    ],
                    "teacher_privileged": label,
                }
                return project(json.dumps(row, ensure_ascii=False), original)

            self.assertEqual(inp("older"), inp("newer"))
            self.assertEqual(inp("older"), ("abc", "question"))

    def test_no_same_future_or_repeat(self):
        date = datetime(2021, 6, 11, 8, tzinfo=UTC)

        def item(q, n, i):
            return Item(q, date + timedelta(seconds=n), i, "txt")

        sample = [
            item("8", 0, 1),
            item("8", 12, 2),
            item("8", -5, 3),
            item("7", -1, 4),
            item("7", -2, 5),
            item("7", -1, 6),
            item("9", -9, 7),
            item("5", -1, 8),
        ]
        hist, c = eligible(item("9", 0, 0), sample, {"5"})
        self.assertEqual([x.pos for x in hist], [3, 4])
        self.assertEqual(c["current"], 1)
        self.assertEqual(c["same"], 1)
        self.assertEqual(c["future"], 1)
        self.assertEqual(c["repeats"], 2)
        self.assertEqual(c["visible"], 1)

    def test_all_ranks_match_old_method(self):
        # The old helper requires a syntactically valid result, even though no score
        # uses it. Run the same archived inputs once all-right and once all-wrong.
        for split in SPLITS:
            for x, (uid, raw, card) in zip(
                self.data[split], load_projected(split), strict=True
            ):
                now, events, visible = public_history(raw, card)
                self.assertEqual(x["id"], uid)
                self.assertEqual(len(events), 199)
                pool, _ = eligible(now, events, set(visible))

                def old(outcome, pool=pool, now=now):
                    def text(v):
                        return f"[{v.q}]\n{v.body}\n时间: {v.when.isoformat()}\n结果: {outcome}"

                    return ranked(
                        {
                            "question_info": text(now),
                            "history_info": [text(q) for q in pool],
                        },
                        limit=len(pool),
                    )

                oracle = old("正确")
                self.assertEqual(oracle, old("错误"))
                for tag, k in [
                    ("knowledge_overlap", "tags"),
                    ("bm25", "bm25"),
                    ("alternating", "alternating"),
                ]:
                    values = oracle[tag]
                    self.assertEqual(
                        [z["qid"] for z in values], x["ranking"][k][: len(values)]
                    )
                    if k != "alternating":
                        for z in values:
                            self.assertEqual(z["score"], x["candidates"][z["qid"]][k])

    def test_panels(self):
        self.assertEqual([len(s) for s in self.data.values()], [128, 140])
        for group in self.data.values():
            for x in group:
                self.assertNotIn(x["current"], x["candidates"])
                self.assertFalse(set(x["visible"]) & set(x["candidates"]))
                self.assertEqual(tuple(x["ranking"]), METHODS)
                for selected in x["ranking"].values():
                    self.assertEqual(set(selected), set(x["candidates"]))
                    self.assertEqual(len(selected), len(set(selected)))
                for item in x["candidates"].values():
                    self.assertLess(
                        datetime.fromisoformat(item["when"]),
                        datetime.fromisoformat(x["cutoff"]),
                    )
        self.assertEqual(len(self.data["dev"][117]["visible"]["1315"]), 2)

    def test_static_formula(self):
        self.assertEqual(form_relation(None, None), (0, 0, 0))
        self.assertEqual(form_relation(("A", "B", "C"), None), (0, 0, 0))
        self.assertEqual(form_relation(("A", "B", "C"), ("A", "D", "C")), (1, 0, 1))
        self.assertEqual(form_relation(("A", "B", "C"), ("A", "B", "C")), (1, 1, 1))
        for group in self.data.values():
            for x in group:
                if not x["math"]:
                    self.assertEqual(
                        x["ranking"]["alternating"], x["ranking"]["formula"]
                    )

    def test_reference_counts_and_bounds(self):
        expected = read(ROOT / "score01/summary.json")
        for split in SPLITS:
            group = self.scores[split]
            self.assertEqual(summaries(group), expected[split])
            base = expected[split]["base"]
            for method in METHODS:
                for k in (1, 2):
                    ack = expected[split]["methods"][method][str(k)]
                    self.assertEqual(
                        ack["any"], base["people"]["card_any"] + ack["first_hit"]
                    )
                    self.assertLessEqual(ack["any"], base["people"]["unbounded_any"])
                    self.assertLessEqual(
                        ack["ids"], base["person_qid"]["new_ceiling_" + str(k)]
                    )
                    self.assertEqual(ack["n"], k * len(group))
                    self.assertEqual(
                        ack["any_new"], sum(hit(x, method, k)["any_new"] for x in group)
                    )
        dev = expected["dev"]["base"]["people"]
        self.assertEqual(
            (dev["off_card"], dev["off_card_past"], dev["tie_only"]), (62, 21, 41)
        )
        self.assertEqual((dev["unique_visible"], dev["unique_strict"]), (56, 69))
        self.assertEqual((dev["card_any"], dev["unbounded_any"]), (58, 72))

    def test_near_distinct(self):
        for group in self.scores.values():
            self.assertEqual(near_summary(group)["text_cluster"]["new_possible"], 0)
            for x in group:
                for source, alts in x["near"].items():
                    self.assertTrue(all(a["qid"] != source for a in alts))

    def test_folder_scope(self):
        with self.assertRaises(ValueError):
            stage("../outside")
