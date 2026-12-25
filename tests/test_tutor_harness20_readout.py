"""Re-run audit mechanics completely offline on the local evidence and frozen training receipts."""

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.tutor_harness20 import (
    DK,
    RAW,
    ROOT,
    SRC,
    J,
    dump,
    read,
    rows,
    sha,
)
from scripts.experiments.tutor_harness20.__main__ import (
    eligible_smoke,
    reference_control,
)
from scripts.experiments.tutor_harness20.audit import fit_check
from scripts.experiments.tutor_harness20.design import tokenizer
from scripts.experiments.tutor_harness20.observed import assess
from scripts.experiments.tutor_harness20.reference import summarize_refs


class Readout(unittest.TestCase):
    def test_mixed_metadata_skip_and_exact_payload(self):
        folder = Path(".codex_tmp/harness20")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as t:
            root = Path(t)
            module = "scripts.experiments.tutor_harness20.__main__"
            for n in ("refs01", "b0_smoke99", "b0_fit99", "junk"):
                (root / n).mkdir()
                dump(root / n / "verified.json", {"api": 0, "deterministic": True})
            with patch(module + ".ROOT", root), patch(module + ".LOSS", root):
                for sm in (True, False):
                    with self.assertRaisesRegex(RuntimeError, "deterministic B0"):
                        reference_control(sm)
                for kind, arm in (
                    ("probe", "probe"),
                    ("fit", "math"),
                    ("fit", "select"),
                ):
                    payload = root / arm / "payload"
                    payload.mkdir(parents=True)
                    (payload / "source").write_text("pinned", encoding="utf8")
                    cfg = {
                        "kind": kind,
                        "treatment": arm,
                        "smoke": True,
                        "sha": {"source": sha(payload / "source")},
                    }
                    self.assertIsNone(eligible_smoke(cfg))
                    dump(payload / "bind.json", cfg)
                    report = {
                        "kind": kind,
                        "treatment": arm,
                        "smoke": True,
                        "passed": True,
                        "bind": sha(payload / "bind.json"),
                    }
                    dump(payload.parent / "verified.json", report)
                    self.assertEqual(eligible_smoke(cfg), arm)
                    self.assertIsNone(eligible_smoke(dict(cfg, sha={})))

    def test_raw_scope_and_digits_independent(self):
        records = rows(ROOT / "refs01/references.jsonl")
        summaries = summarize_refs(records)
        self.assertEqual(
            summaries["exclusive"],
            {"none": 66, "all_tie": 31, "all_earlier": 29, "mixed": 2},
        )
        self.assertEqual(summaries["mixed"], [97, 124])
        lookup = {x["sample_id"]: x["messages"][1]["content"] for x in rows(RAW)}
        tok = tokenizer()
        for x, g, raw in zip(
            records,
            rows(J / "result/rollouts.jsonl"),
            rows(DK / "fit.jsonl"),
            strict=True,
        ):
            self.assertEqual(x["id"], g["id"])
            data = lookup[x["id"]].split("### CURRENT QUESTION")[0]
            events = [
                v for v in re.split(r"(?m)(?=^\[\d+\]\s*$)", data) if v.startswith("[")
            ]
            self.assertEqual(len(events), 199)
            for q in x["outside"]:
                stamps = [
                    e.rsplit("时间: ", 1)[-1].splitlines()[0]
                    for e in events
                    if e.startswith("[" + q + "]\n")
                ]
                self.assertTrue(stamps)
                self.assertEqual(q in x["before"], min(stamps) < x["cutoff"])
                self.assertEqual(q in x["equal"], min(stamps) == x["cutoff"])
            for d in x["refs"]:
                self.assertEqual(tok.decode(d["digits"]), d["qid"])
                begin = d["positions"][0]
                end = d["positions"][-1] + 1
                self.assertTrue(raw["content"].startswith(tok.decode(g["gold"][:end])))
                self.assertEqual(len(tok.decode(g["gold"][:begin])), d["offset"][0])
                self.assertTrue(all(grad > 0 for grad in d["gradient_norm"]))
        gv = summaries["by_kind"]
        self.assertEqual(gv["outside_earlier"]["digits_with_nonzero_ce"], 142)
        self.assertEqual(gv["outside_tie"]["digits_with_nonzero_ce"], 133)

    def test_observed_original_token_spans(self):
        folder = ROOT / "observed02"
        cfg = read(folder / "frozen.json")
        self.assertEqual(sha(folder / "labels.jsonl"), cfg["labels"])
        self.assertEqual(cfg["labels"], sha(ROOT / "observed01/labels.jsonl"))
        self.assertEqual(cfg["source"], sha(SRC / "observed.py"))
        self.assertEqual(cfg["results_present"], [])
        tok = tokenizer()
        for x, d in zip(
            rows(folder / "labels.jsonl"), rows(DK / "draft.jsonl"), strict=True
        ):
            self.assertEqual(x["id"], d["id"])
            a = x["anchor"]
            if a:
                self.assertEqual(a["ids"], d["tokens"][a["begin"] : a["end"]])
                start = tok.decode(d["tokens"][: a["begin"]])
                end = tok.decode(d["tokens"][: a["end"]])
                self.assertEqual(start + a["piece"], end)
                self.assertTrue(start.endswith(a["prefix_last"]))
                self.assertTrue(d["content"].startswith(end))
                self.assertEqual(end[a["offset"]], a["char"])

    def test_paired_sign(self):
        cases = []
        for lab in ("right", "wrong", "image", "none"):
            cases.append(
                {
                    "label": lab,
                    "q": "1",
                    "cluster": "c",
                    "observed": {
                        "a": {"p": 0.75, "lp": -0.3},
                        "b": {"p": 0.5, "lp": -0.6},
                    },
                }
            )
        self.assertEqual(assess(cases, "a", "b")["mean"]["mass"], 0.0)
        self.assertEqual(assess(cases[:1], "a", "b")["mean"]["mass"], 0.25)
        self.assertEqual(assess(cases[1:2], "a", "b")["mean"]["mass"], -0.25)

    def test_existing_b0_train_readback(self):
        # Original matched control is checked against itself, without running training or editing the source.
        b = reference_control(True)
        folder = Path(".codex_tmp/harness20")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as t:
            tmp = Path(t)
            for p in (
                list((b / "payload").glob("*"))
                + list((b / "result").glob("*.*"))
                + [b / "result/adapter/adapter_model.safetensors"]
            ):
                target = tmp / p.relative_to(b)
                target.parent.mkdir(exist_ok=True, parents=True)
                target.hardlink_to(p)
            fixed = rows(ROOT / "probe_smoke01/panel.jsonl")
            meta = dict(
                read(b / "payload/bind.json"),
                control=b.name,
                control_verified=sha(b / "verified.json"),
                treatment="joint",
            )
            result = fit_check(
                tmp,
                meta,
                fixed,
                rows(J / "payload/fit.jsonl"),
                rows(J / "payload/dev.jsonl"),
                read(b / "result/done.json"),
            )
            self.assertEqual(result["student"], read(b / "verified.json")["student"])
            self.assertEqual(result["online"], 604)
            self.assertEqual(result["ce"], 740)
            self.assertEqual(read(tmp / "audit.json")["first_kl_changed"], 0)


if __name__ == "__main__":
    unittest.main()
