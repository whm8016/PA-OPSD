"""No network. Test actual training cases, rejection paths and paired statistics."""

import unittest, tempfile, json
from pathlib import Path
from scripts.experiments.study_cards.teacher420.audit import check
from scripts.experiments.study_cards.teacher420.analysis import (
    effect,
    root,
    read,
    obj,
    sha,
    dump,
)


class Teacher(unittest.TestCase):
    def test_reject_old(self):
        with self.assertRaises(AssertionError):
            check(root / "plan01")

    def test_panel(self):
        self.assertEqual(check(root / "plan02"), obj(root / "audit02.json"))

    def test_swapped(self):
        src = root / "plan02"
        with tempfile.TemporaryDirectory(dir=".codex_tmp") as name:
            dst = Path(name)
            (dst / "tasks.jsonl").write_bytes((src / "tasks.jsonl").read_bytes())
            rows = read(src / "cases.jsonl")
            rows[0]["focus"] = rows[1]["focus"]
            (dst / "cases.jsonl").write_text(
                "\n".join(json.dumps(x) for x in rows), encoding="utf8"
            )
            dump(
                dst / "plan.json",
                dict(obj(src / "plan.json"), cases=sha(dst / "cases.jsonl")),
            )
            with self.assertRaises(AssertionError):
                check(dst)

    def test_missing(self):
        def case(q, b, a):
            return dict(
                qid=q,
                views={
                    k: dict(content=str(v), values=[v] * 6)
                    for k, v in [("B", b), ("A", a)]
                },
            )

        s = effect(
            [case("a", 5, 3), case("a", 3, 3), case("b", 1, 3), case("b", None, 3)],
            "B",
            "A",
        )
        self.assertEqual(s["win_tie_loss"], [1, 1, 1])
        self.assertEqual(s["bounds"], [-0.5, 0.5])
        self.assertEqual(s["paired"], 3)
        self.assertEqual(s["ci"], [-2.0, 1.0])

    def test_smoke(self):
        x = read(root / "short02/short.jsonl")
        self.assertEqual(len(x), 9)
        if (root / "gpu02/verified.json").exists():
            self.assertEqual(x, read(root / "gpu02/result/responses.jsonl")[:9])


if __name__ == "__main__":
    unittest.main()
