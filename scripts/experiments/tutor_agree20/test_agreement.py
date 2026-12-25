"""Synthetic answers only. The sample test opens the public input, never a real response."""

import random
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import ROOT, header, lines, sha
from .agreement import combine, compare, complete, metrics
from .panel import load
from .review import annotate, chain, create, deal, lock, open_deck, validate_code


class Tests(unittest.TestCase):
    def test_sample(self):
        dev, checked, taken = load()
        text = [i for i, v in enumerate(dev) if "image_" not in header(v)]
        self.assertEqual(len(text), 86)
        self.assertEqual(
            [x["ix"] for x in taken], random.Random(20261220).sample(text, 24)
        )
        self.assertEqual(len({v["q"] for v in taken}), 21)
        self.assertEqual(len(checked), 63)

    def test_valid_code(self):
        for code in ("Dc", "En", "Ef", "Ew", "Ec", "Un", "Pf", "Pn"):
            validate_code(code, "原句", "给出完整原句", "原句内容")
        for code in ("Dw", "PnX", "Pc", "Uc", "Uw", "Dn", "Pw", ""):
            with self.assertRaises(ValueError):
                validate_code(code, "句", "原因应当明确", "原句")
        with self.assertRaises(ValueError):
            validate_code("Pn", "错字", "原因应当明确", "原句")
        with self.assertRaises(ValueError):
            validate_code("Un", "  ", "原因应当明确", "  ")
        validate_code("Un", "<空>", "未输出任何文字", "")

    def test_blind_dedup(self):
        def fake(q, txt, g):
            return {
                "group": g,
                "q": q,
                "ix": 0,
                "ordinal": 1,
                "question": "示例",
                "calculation": "1",
                "answer": txt,
            }

        material = [
            fake("1", "相同", "x"),
            fake("1", "相同", "y"),
            fake("2", "相同", "z"),
            fake("1", "相同 ", "z2"),
        ]
        page, mapping = create(material, {}, 2)
        self.assertEqual(len(page), 3)
        self.assertEqual(mapping[0]["key"], mapping[1]["key"])
        self.assertTrue(
            all(set(x) == {"j", "answer", "calculation", "question"} for x in page)
        )
        self.assertEqual(page, create(material[::-1], {}, 2)[0])
        prior = {mapping[0]["key"]: {"q": "1"}}
        pending, idx = create(material, prior, 3)
        self.assertEqual(len(pending), 2)
        self.assertTrue(all(r["j"] is None for r in idx[:2]))

    def test_wrong_header_and_quote(self):
        page, m = create(
            [
                {
                    "group": "synthetic",
                    "q": "1",
                    "ix": 0,
                    "ordinal": 1,
                    "question": "示例",
                    "calculation": "1",
                    "answer": "原文",
                }
            ],
            {},
            3,
        )
        with self.assertRaises(ValueError):
            annotate(page, m, "# different\n1\tPn\t原文\t情况正常明确", "digest")
        with self.assertRaises(ValueError):
            annotate(page, m, "# digest\n1\tPn\t不存在\t情况正常明确", "digest")
        with self.assertRaises(ValueError):
            annotate(page, m, "# digest", "digest")

    def test_kappa(self):
        a = metrics([("En", "En"), ("En", "Pn"), ("Pn", "Pn"), ("Pn", "En")])
        self.assertEqual(a["main"]["kappa"], 0)
        self.assertEqual(a["error"]["kappa"], 0)
        self.assertEqual(a["main"]["agreement"], 0.5)
        b = metrics([("Un", "Un"), ("Pn", "Pf")])
        self.assertIsNone(b["error"]["kappa"])
        self.assertEqual(b["main"]["kappa"], 1.0)
        self.assertEqual(b["double_code"]["agreement"], 0.5)

    def test_weighting(self):
        first = {
            "1": {"q": "a", "main": "P", "disclosure": "n"},
            "2": {"q": "b", "main": "P", "disclosure": "n"},
        }
        second = {**first, "2": {"q": "b", "main": "E", "disclosure": "w"}}
        records = [{"key": "1"}, {"key": "1"}, {"key": "2"}]
        report, _ = combine(first, second, records)
        self.assertEqual(report["by_occurrence"]["main"]["agreement"], 2 / 3)
        self.assertEqual(report["by_unique"]["main"]["agreement"], 1 / 2)
        with self.assertRaises(ValueError):
            combine({}, second, records)

    def test_mocked_batches_and_first_read_gate(self):
        dev, _, _ = load()
        cases = {f"fake_{i}": f"mock_{i}" for i in range(18)}

        def obtain(path, panel, enc):
            assert panel == dev
            return [
                {"id": x["id"], "content": "原句" if path != "mock_4" else "原句。"}
                for x in panel
            ], {}

        # The batch source module and archived-response handler are both replaced.
        with (
            TemporaryDirectory(dir=ROOT) as tmp,
            patch("scripts.experiments.tutor_agree20.ROOT", Path(tmp)),
            patch("scripts.experiments.tutor_agree20.review.ROOT", Path(tmp)),
            patch("scripts.experiments.tutor_agree20.review.obtain", obtain),
            patch.dict(
                sys.modules,
                {
                    "scripts.experiments.tutor_loss20.history_review": SimpleNamespace(
                        JOBS=cases
                    )
                },
            ),
            redirect_stdout(StringIO()),
        ):
            root = Path(tmp)
            last = "-"
            for n in range(6):
                folder = root / f"deck{n}"
                folder.mkdir()
                deal(folder, list(cases)[3 * n : 3 * n + 3], last)
                _, page, _ = open_deck(folder)
                self.assertEqual(len(page), 21 if n < 2 else 0)
                labels = root / f"review{n}.tsv"
                labels.write_text(
                    "# "
                    + sha(folder / "blind.jsonl")
                    + "\n"
                    + "".join(
                        f"{j + 1}\tPn\t原句\t这是一份样例\n" for j in range(len(page))
                    ),
                    encoding="utf8",
                )
                last = f"lock{n}"
                target = root / last
                target.mkdir()
                lock(target, folder, labels)
                if n != 5:
                    with self.assertRaises(ValueError):
                        compare(root, last, [root / "does_not_exist.jsonl"])
            second, index = complete(last)
            self.assertEqual(len(second), 42)
            self.assertEqual(len(index), 432)
            report = root / "example"
            report.mkdir()
            lines(root / "fake.jsonl", list(second.values()))
            compare(report, last, [root / "fake.jsonl"])
            self.assertTrue((report / "complete.json").is_file())
            (root / last / "labels.jsonl").write_text("tampered", encoding="utf8")
            with self.assertRaises(AssertionError):
                chain(last)
