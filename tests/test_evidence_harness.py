"""CPU checks for public evidence, counterfactual controls and structured memory."""

import unittest

import numpy as np

from scripts.experiments.study_cards.harness.audit import paired
from scripts.experiments.study_cards.harness.features import fields
from scripts.experiments.study_cards.harness.harness import combine, screen
from scripts.experiments.study_cards.harness.learn import fit_choice, mentioned, targets
from scripts.experiments.study_cards.harness.memory import revise, solve
from scripts.experiments.study_cards.harness.swap import intervene, robust


def record(qid, day, mark="正确", tag="计数"):
    return f"[{qid}]\n单选: 数字有几个？\nA: 1; B: 2; C: 3\n知识点: {tag}\n时间: 2020-01-{day:02}T01:00:00\n结果: {mark}"


def candidate(j, q, sim, ok=1, unique=True):
    return {
        "q": q,
        "pos": j,
        "unique": unique,
        "x": [
            sim,
            sim,
            0,
            int(sim > 0),
            ok,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            sim / np.e,
            sim / np.e,
            0,
            0,
            0,
        ],
    }


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.h = [
            record(1, 1),
            record(2, 1, "错误"),
            record(3, 2),
            record(4, 2, tag="几何"),
            record(5, 3),
        ]
        self.c = record(7, 3, "错误")
        self.events = [(i, fields(t), t) for i, t in enumerate(self.h, 1)] + [
            (0, fields(self.c), self.c)
        ]

    def test_hold_current_out(self):
        self.assertIsNone(solve("2020年1月3日一共做错了几道题目？", self.events))
        self.assertEqual(
            solve("记录[7]的作答结果是什么？", self.events)["positions"], [0]
        )

    def test_multifield_fallback(self):
        for q in [
            "记录[1]单选题考察的是什么知识点，学生的作答结果是什么？",
            "请列出记录[1]的选项A、B、C分别是什么？",
            "在2020年1月1日27:00:00答对了几道题？",
            "记录[1]中题目原文是什么，回答结果是什么？",
            "记录[1]到[5]做对了几道题目？",
        ]:
            self.assertIsNone(solve(q, self.events), q)

    def test_unanswered_is_not_false_success(self):
        self.assertIsNone(solve("记录[888]的答题结果是什么？", self.events))
        self.assertIsNone(solve("记录[1]是否答对了？", self.events))
        self.assertEqual(
            solve("记录[1]的选项B内容是什么？", self.events)["answer"], "2"
        )
        self.assertEqual(
            revise(
                ["a", "b", "c"], self.c, self.h, ["A: 有; B: 未知", "没法猜", "未知"]
            )[0],
            ["A: 有; B: 未知", "没法猜", "Unknown"],
        )

    def test_count_ids(self):
        q = "在2020年1月1日至2020年1月2日，知识点包含“计数”的题目答对了几道？请列出题号。"
        z = solve(q, self.events)
        self.assertEqual(z["positions"], [1, 3])
        self.assertEqual(z["answer"], "2道，题号为[1], [3]")

    def test_slot_matching(self):
        new, mapping = intervene(self.c, self.h)
        self.assertEqual(mapping, [0, 3, 2, 1, 4, 5])
        self.assertEqual(intervene(self.c, new)[0], self.h)
        for a, b in zip(self.h, new, strict=True):
            self.assertEqual(fields(a)["date"], fields(b)["date"])
            self.assertEqual(fields(a)["result"], fields(b)["result"])

    def test_budget_and_screen(self):
        a = {"bm25": [2, 1], "stable": [2, 3], "joint": [2, 3, 1]}
        self.assertEqual(combine(a), [2, 3, 1])
        self.assertEqual(combine({k: [] for k in a}), [])
        pool = [
            candidate(1, "1", 0),
            candidate(2, "2", 0.35),
            candidate(3, "2", 0.4, unique=False),
        ]
        self.assertEqual(screen({"pool": pool}, combine(a)), [2])

    def test_reference_scope(self):
        self.assertEqual(mentioned("题[1, 2]和[4]-[6]、7"), {"1", "2", "4", "5", "6"})
        self.assertEqual(
            targets({"pool": [candidate(1, "1", 0.8, unique=False)]}, "[1]"), []
        )

    def test_choice_gradient(self):
        x = {
            "pool": [candidate(1, "1", 0.8), candidate(2, "2", 0)],
            "base": {"bm25": [1], "knowledge_overlap": [1]},
        }
        w = fit_choice([x], [{"reason": "[1]"}], "reason")
        self.assertLess(w["gradient"], 0.001)
        self.assertGreater(np.linalg.norm(w["w"]), 0)
        self.assertEqual(robust(x, {"reason": w, "content": w})["joint"][0], 1)

    def test_question_pairing(self):
        z = paired([{"qid": "a"}, {"qid": "a"}], [0, 1], [1, 0])
        self.assertEqual(
            (z["clusters"], z["win"], z["loss"], z["ci"]), (1, 1, 1, [0.0, 0.0])
        )
