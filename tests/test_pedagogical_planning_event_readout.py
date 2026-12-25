"""Small tests of event boundaries, aggregation, controls and macro F1."""

import unittest

import numpy as np
import torch

from scripts.experiments.pedagogical_planning.event_readout.features import (
    event,
    query,
    summary,
)
from scripts.experiments.pedagogical_planning.event_readout.learn import (
    Readout,
    cross_pairs,
    pairloss,
)
from scripts.experiments.pedagogical_planning.event_readout.refine import multiple
from scripts.experiments.pedagogical_planning.event_readout.score import fscore
from scripts.experiments.pedagogical_planning.event_readout.stress import personal


def record(q, second, ok):
    return event(
        f"[{q}]\n填空: 求和\n知识点: 计算, 加法\n时间: 2021-05-02T10:01:{second}\n结果: "
        + ("正确" if ok else "错误")
    )


class Tests(unittest.TestCase):
    def setUp(self):
        self.events = [
            record(9, "01.002", True),
            record(9, "01.003", False),
            record(10, "01.003", False),
        ]

    def test_preserve_time(self):
        a, b, c = self.events
        self.assertEqual([v for v in [a, b] if v["date"] < c["date"]], [a])
        self.assertEqual(summary([a], c)[2], 1)
        self.assertEqual(summary([a, b], c)[2], 0.5)

    def test_multiple(self):
        opts, _, ix, _ = multiple(self.events, "2021年5月2日共几道题？", np.zeros(3))
        self.assertEqual(ix, [0, 1])
        self.assertEqual(opts["both"], "2道，题号为[9], [9]")

    def test_current(self):
        q = "记录[10]的作答结果是什么？"
        self.assertEqual(query(q, self.events)[:, 1].tolist(), [0, 0, 1])
        self.assertEqual(multiple(self.events, q, np.zeros(3))[2], [2])

    def test_filter(self):
        self.assertEqual(
            multiple(self.events, "在2021年5月2日答错几道题？", np.zeros(3))[2], [1]
        )

    def test_masked(self):
        net = Readout()
        x = torch.rand(1, 3, 24)
        z = torch.zeros(1, 18)
        mask = torch.tensor([[True, True, False]])
        a = net(z, x, mask)
        x[0, 2] = 1000
        self.assertTrue(torch.equal(a, net(z, x, mask)))
        self.assertTrue(torch.allclose(a, net(z, x.flip(1), mask.flip(1))))

    def test_cross(self):
        y = np.array([1, 1, 2, 2])
        i, j = cross_pairs(y, np.array(["a", "a", "a", "b"]))
        self.assertEqual(len(i), 3)
        self.assertNotIn(3, j.tolist())
        l = torch.zeros(4, 4, requires_grad=True)
        pairloss(l, torch.tensor(y), (i, j)).backward()
        self.assertEqual(l.grad[3].norm(), 0)
        self.assertGreater(l.grad[2].norm(), 0)

    def test_fscore(self):
        self.assertEqual(fscore(np.diag([0, 3, 2, 2])), 0.75)

    def test_control(self):
        s = [
            {
                "id": i,
                "qid": 1,
                "cluster": "a",
                "body": "x",
                "gold": i,
                "diagnosis": {"test": i},
            }
            for i in [1, 2, 3]
        ]
        self.assertEqual(personal(s, "test")["rates"], [1.0, 0.0, 1.0])
