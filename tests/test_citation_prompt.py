import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.opd_evolver import citation_prompt as cp


class CitationPromptTest(unittest.TestCase):
    def test_bounded_citations_and_paired_failures(self):
        self.assertEqual(
            cp.mentioned("隔了30天，[2，4]、[7]-[9]，[100-125]"),
            {"2", "4", "7", "8", "9"},
        )
        rows = [
            {"gold": "a", "plain": "a", "cited": "", "other": "a"},
            {"gold": "b", "plain": "a", "cited": "b", "other": "a"},
            {"gold": "b", "plain": "b", "cited": "b", "other": "b"},
        ]
        self.assertEqual(cp.compare(rows)["cited_vs_other"], {"fixed": 1, "lost": 1})
        self.assertEqual(cp.compare(rows)["rows"], 3)

    def test_two_arm_smoke_then_resume_and_refuse_tampered_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packet = root / "packet"
            packet.mkdir()
            ids = [f"key-{i}" for i in range(74)]
            labels = [
                {"id": k, "gold": "Recall Failure", "plain": "Recall Failure"}
                for k in ids
            ]
            cp.a.write_rows(packet / "labels.jsonl", labels)
            cp.a.write_rows(
                packet / "audit.jsonl",
                ({"id": k, "pairs": [{"close": True}]} for k in ids),
            )
            files = {p.name: cp.a.digest(p) for p in packet.iterdir()}
            cp.a.write_json(
                packet / "plan.json",
                {
                    "ids": ids,
                    "base": "test-base",
                    "bundle": cp.evaluation.BUNDLE,
                    "implementation": cp.a.digest(Path(cp.__file__)),
                    "files": files,
                },
            )
            for arm in cp.ARMS:
                (packet / arm).mkdir()
            generated = root / "generations"
            generated_ids = []

            def infer(official, model, output, python, port, **kwargs):
                self.assertTrue(kwargs["base_only"] and kwargs["include_base"])
                self.assertEqual(kwargs["tests"], "queries.jsonl")
                (n,) = kwargs["run_sizes"]
                path = output / cp.prediction(official.name, n).relative_to(
                    official.name
                )
                path.parent.mkdir(exist_ok=True)
                old = list(cp.a.rows(path)) if path.exists() else []
                seen = {r["_key"] for r in old}
                expected = 0 if n == 2 else 2
                self.assertEqual(len(seen), expected)
                todo = [k for k in ids[:n] if k not in seen]
                generated_ids.extend((official.name, k) for k in todo)
                cp.a.write_rows(
                    path,
                    old
                    + [
                        {"_key": k, "diagnosis": "Recall Failure", "reason": "ok"}
                        for k in reversed(todo)
                    ],
                )

            with (
                patch.object(cp.evaluation, "dev_inputs"),
                patch.object(cp.scale, "verify_runtime"),
                patch.object(cp.scale, "infer", side_effect=infer),
            ):

                def run(phase):
                    cp.run(packet, root, root, generated, 18154, phase)

                with self.assertRaises(FileNotFoundError):
                    run("full")
                run("smoke")
                (generated / "smoke" / "offline_smoke.json").unlink()
                run("smoke")
                run("full")
                run("full")
                self.assertEqual(len(generated_ids), 148)
                self.assertEqual(len(set(generated_ids)), 148)
                cp.score(packet, generated, root / "score")
                self.assertEqual(
                    cp.a.read_json(root / "score/summary.json")["correct"]["cited"], 74
                )
                path = generated / "full" / cp.prediction("cited", 74)
                with path.open("a", encoding="utf8") as f:
                    f.write("\n")
                with self.assertRaisesRegex(ValueError, "predictions changed"):
                    run("full")
