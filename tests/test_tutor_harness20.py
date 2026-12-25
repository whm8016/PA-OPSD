"""Local fixed-panel, archived training and small CPU gradient checks. No SSH/HTTP/GPU."""

import ast
import copy
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.experiments.tutor_harness20 import (
    ARMS,
    DK,
    ROOT,
    J,
    card,
    dump,
    lines,
    rows,
    sha,
)
from scripts.experiments.tutor_harness20.__main__ import stage
from scripts.experiments.tutor_harness20.audit import measure_probes, probe_check
from scripts.experiments.tutor_harness20.design import (
    INDEX,
    ITEMS,
    RAW,
    build,
    citation,
    encode,
    ids,
    messages,
    rank_success,
    verify_history,
    visible,
)
from scripts.experiments.tutor_harness20.gpu import contrast, decompose


def archived(module, function):
    with zipfile.ZipFile(J / "payload/code.zip") as z:
        raw = z.read("scripts/experiments/study_cards/" + module + ".py").decode()
    fn = next(
        n
        for n in ast.parse(raw).body
        if isinstance(n, ast.FunctionDef) and n.name == function
    )
    scope = {"torch": torch}
    exec(compile(ast.Module([fn], type_ignores=[]), "<original.py>", "exec"), scope)  # noqa: S102 - named functions from the pinned archive
    return scope[function]


class HarnessCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full, cls.src, cls.dev, cls.stats = build()
        cls.templates = {x["q"]: x for x in rows(ITEMS)}
        cls.raw = {x["sample_id"]: x["messages"][1]["content"] for x in rows(RAW)}
        cls.person = {x["sample_id"]: x for x in rows(INDEX / "train420.jsonl")}
        cls.pairs = {(x["old"], x["current"]): x for x in rows(INDEX / "pairs.jsonl")}

    def test_panel(self):
        self.assertEqual((len(self.full), len(self.dev)), (128, 140))
        self.assertEqual((self.stats["qids"], self.stats["clusters"]), (57, 53))
        self.assertEqual(self.stats["same_time"], 143)
        self.assertEqual(self.stats["prior_records"], 309)
        self.assertEqual(self.stats["distinct_olds"], 56)
        self.assertEqual(
            self.stats["draft_status"],
            {"allowed": 64, "outside": 28, "absent": 35, "no_success": 1},
        )

    def test_unchanged_bounds_and_time(self):
        x = self.src[1]
        set_id = x["id"]
        bad = copy.deepcopy(
            next(v for v in rows(DK / "fit.jsonl") if v["id"] == set_id)
        )
        t = next(iter(visible(bad).values())).split("时间: ")[-1].splitlines()[0]
        cutoff = self.person[set_id]["cutoff"]
        bad["public"][1]["content"] = bad["public"][1]["content"].replace(t, cutoff)
        with self.assertRaises(AssertionError):
            verify_history(bad, self.raw[set_id], self.person[set_id])

    def test_messages_visibility_and_placebo(self):
        for x, orig in zip(self.full, self.src, strict=True):
            msg = x["messages"]
            self.assertEqual(msg["joint"], orig["teacher"])
            self.assertEqual(msg["public"], orig["public"])
            snap = copy.deepcopy(orig)
            snap["content"] = "⚠ CE-SENTINEL"
            snap["teacher"][1]["content"] += "TEACHER_ONLY"
            rank = rank_success(snap, self.person[x["id"]], self.pairs)
            self.assertEqual(rank, x["rank"])
            altered = messages(snap, rank, self.templates[x["current"]])
            self.assertEqual(encode(altered["public"]), encode(orig["public"]))
            self.assertEqual(x["lengths"]["math"], x["lengths"]["neutral"])
            for k in ("other", "select", "brief", "neutral", "math"):
                old = visible(orig)
                new = visible({"public": msg[k]})
                self.assertEqual(list(old), list(new))
                for q, v in new.items():
                    self.assertEqual(v.splitlines()[-2:], old[q].splitlines()[-2:])
                self.assertEqual(
                    sum(v == old[q] for q, v in new.items()),
                    int(bool(x["allowed"]) and k != "brief"),
                )
            self.assertNotIn(x["choice"]["prefix"], str(msg))
            self.assertEqual(
                card({"public": msg["math"]}), card({"public": msg["neutral"]})
            )

    def test_true_branch(self):
        self.assertEqual(
            citation(ids("做过[3816]，再看"), ["3813"])["path"][-1]["valid"], ids("3")
        )
        self.assertEqual(citation(ids("写[11]"), ["111"])["status"], "length_mismatch")
        self.assertEqual(citation(ids("看[1101]"), [])["status"], "no_success")
        self.assertEqual(citation(ids("……"), ["1101"])["status"], "absent")
        for x in self.full:
            v = x["choice"]
            self.assertEqual(v["tokens"] + [v["right"]], ids(v["prefix"] + v["yes"]))
            self.assertEqual(v["tokens"] + [v["wrong"]], ids(v["prefix"] + v["no"]))
            self.assertNotEqual(v["right"], v["wrong"])

    def test_invalid_tag(self):
        for name in ("../", "a:b", "a/b", ""):
            with self.assertRaises(ValueError):
                stage(name)
        self.assertEqual(stage("probe_smoke01"), ROOT / "probe_smoke01")

    def test_analytic_derivative(self):
        torch.manual_seed(42)
        fn = archived("bridge_opd", "loss_fn")
        for n in (1, 7, 8, 9, 96, 192):
            s = torch.randn(n, 23, requires_grad=True)
            t = torch.randn(n, 23, requires_grad=True)
            seq = list(range(n))
            seq = [i % 23 for i in seq]
            out = decompose(
                s.detach(),
                t.detach(),
                seq,
                [{"index": 0, "valid": [0, 1], "observed": 0}],
            )
            loss = fn(s, t, "forward")
            loss.backward()
            self.assertIsNone(t.grad)
            self.assertAlmostEqual(loss.item(), out["fkl"], places=5)
            self.assertAlmostEqual(
                t[0].detach().softmax(0)[:2].sum().item(),
                out["digits"][0]["mass"],
                places=6,
            )
            ww = torch.ones(n)
            ww[:8] = 3
            expected = (ww / ww.sum()) * torch.tensor(out["raw_grad_norm"])
            self.assertTrue(torch.allclose(expected, s.grad.norm(dim=-1), atol=2e-7))
        c = contrast(torch.tensor([0.0, 4.0, 2.0]), 1, 2)
        self.assertEqual(c["margin"], 2.0)
        self.assertEqual(c["top"], 1)

    def test_shift_uses_last_prompt_for_first_target(self):
        fn = archived("content_opsd", "logits")

        class Toy:
            def parameters(self):
                yield torch.ones(1)

            def __call__(self, input_ids, logits_to_keep, use_cache):
                assert not use_cache
                return SimpleNamespace(
                    logits=input_ids[:, -logits_to_keep:].unsqueeze(-1)
                )

        p = [9, 8, 7]
        seq = [1, 2, 3]
        t = Toy()
        self.assertEqual(fn(t, p, seq).flatten().tolist(), [7, 1, 2])
        self.assertEqual(fn(t, p, [14]).item(), 7)
        self.assertEqual(fn(t, p, [14]).item(), fn(t, p, [15]).item())

    def test_smoke_readback_and_failure(self):
        parent = Path(".codex_tmp/harness20")
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as d:
            j = Path(d)
            p = j / "payload"
            r = j / "result"
            p.mkdir()
            r.mkdir()
            material = []
            raw = []
            unique = 0
            for i, x in enumerate(self.full):
                material.append(
                    dict(
                        {
                            k: x[k]
                            for k in (
                                "id",
                                "messages",
                                "choice",
                                "citation",
                                "trajectory",
                                "lengths",
                            )
                        },
                        archived_public=encode(x["messages"]["public"]),
                    )
                )
                if i >= 4:
                    continue
                keys = {}
                for a in ARMS:
                    prompt = encode(x["messages"][a])
                    keys.setdefault(tuple(prompt), a)
                    z = 0 if a == "public" else 0.02
                    raw.append(
                        {
                            "id": x["id"],
                            "row": i,
                            "arm": a,
                            "source": keys[tuple(prompt)],
                            "prompt": prompt,
                            "trajectory": x["trajectory"],
                            "math_prefix": x["choice"]["tokens"],
                            "kl": [z] * len(x["trajectory"]),
                            "raw_grad_norm": [z] * len(x["trajectory"]),
                            "sampled_logp": [-2.0] * len(x["trajectory"]),
                            "fkl": z,
                            "equal_fkl": z,
                            "choice": {
                                "yes": 1.0,
                                "no": -1.0,
                                "margin": 2.0,
                                "logp": [-2.0, -4.0],
                            },
                            "digits": [
                                {
                                    "index": q["index"],
                                    "mass": 0.5,
                                    "ids": q["valid"],
                                    "raw": [1.0] * len(q["valid"]),
                                    "public": 0.5,
                                }
                                for q in x["citation"]["path"]
                            ],
                        }
                    )
                unique += len(keys)
            bind = {"smoke": True}
            dump(p / "bind.json", bind)
            lines(p / "probe.jsonl", material)
            lines(r / "scores.jsonl", raw)
            done = {
                "bind": sha(p / "bind.json"),
                "scores_sha": sha(r / "scores.jsonl"),
                "n": 4,
                "steps": 0,
                "updates": 0,
                "backwards": 0,
                "trainable_during_probe": 0,
                "api": 0,
                "first_logits_equal": True,
                "deterministic": True,
                "arms": list(ARMS),
                "forwards": 2 * unique + 3,
                "unique": unique,
            }
            got = probe_check(j, bind, self.full, done)
            self.assertEqual(got["steps"], 0)
            self.assertEqual(
                measure_probes(rows(j / "paired.jsonl"))["contrasts"][
                    "math_vs_neutral"
                ]["all"]["mean"]["margin"],
                0.0,
            )
            done["steps"] = 1
            with self.assertRaises(AssertionError):
                probe_check(j, bind, self.full, done)


if __name__ == "__main__":
    unittest.main()
