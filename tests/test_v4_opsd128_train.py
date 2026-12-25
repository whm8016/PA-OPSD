"""CPU checks of the same helper files sent to the V4 GPU workers."""
import copy
import importlib.util
import os
from pathlib import Path
import unittest

import torch

from scripts.experiments.v4_opsd128 import train
from scripts.experiments.v4_opsd128 import train_learn as learn


def helper(name):
    path = train.T / (name + ".py")
    assert train.sha(path) == train.read(train.T / "bind.json")["sha"][path.name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestV4Training(unittest.TestCase):
    def test_sampling_budget_and_adapter(self):
        net = torch.nn.Module()
        net.active_adapter = "default"
        calls = []

        def sample(model, tokenizer, prompts, limit, fixed):
            calls.append((model.active_adapter, limit, fixed))
            return [[1] for _ in prompts]

        for arm in "ABCDE":
            expected = [None] * 4 if arm == "A" else [[1]] * 4
            self.assertEqual(learn._sample(net, None, [[2]] * 4, arm, sample), expected)
        self.assertEqual(calls, [("default", 384, False)] * 4)
        self.assertEqual(learn.BUDGET, {"limit": 384, "batch": 1})

    def test_exact_forward_kl_and_gradients(self):
        if not train.T.is_dir():
            self.skipTest("Pinned computation helpers are not installed")
        prior = helper("prior")
        generator = torch.Generator().manual_seed(42)
        for dtype in (torch.float32, torch.bfloat16):
            for n in (1, 33, 384):
                for same in (True, False):
                    s = torch.randn((n, 97), dtype=dtype, generator=generator, requires_grad=True)
                    t = s.detach().clone() if same else torch.randn((n, 97), dtype=dtype, generator=generator)
                    loss = prior.forward_kl(s, t)
                    (loss * .5 / 4).backward()
                    result = learn._check_kl(s, t)
                    self.assertEqual(len(result["kl_gradient"]), n)
                    self.assertIsNone(t.grad)
                    if same:
                        self.assertLess(max(result["kl_gradient"]), 1e-6)
                    else:
                        self.assertGreater(min(result["kl_gradient"]), 0)
                        expected = (s.float().softmax(-1) - t.float().softmax(-1)) * (.125 / n)
                        torch.testing.assert_close(s.grad.float(), expected, rtol=.01, atol=1e-7)
                        s.grad[0].mul_(3)
                        with self.assertRaises(AssertionError):
                            learn._check_kl(s, t)

    def test_ce_includes_last_token(self):
        if not train.T.is_dir():
            self.skipTest("Pinned computation helpers are not installed")
        core = helper("corelearn")
        mask = [1] * 6
        labels = torch.tensor([0, 2, 1, 7, 3, 8])
        for w in (.5, 1.):
            z = torch.zeros((len(labels), 9), requires_grad=True)
            (core.ce_value(z, labels, mask) * w / 4).backward()
            err, token_grad = core.check_ce(z, labels, mask, 4, w)
            self.assertLess(err, .012)
            self.assertGreater(min(token_grad), 0)
            true_logits = z.grad[torch.arange(len(labels)), labels]
            torch.testing.assert_close(true_logits, torch.full_like(true_logits, (1/9-1)*w/(4*6)))

    def test_pinned_cohort(self):
        if not train.PANEL.is_file():
            self.skipTest("Local V4 data is not installed")
        from scripts.experiments.expert21 import encode, prompt
        root = train.V4 / "pack01/v4"
        fit = train.read(train.PANEL)["fit"]
        pool = {x["id"]: x for x in train.rows(root / "sft420.jsonl")}
        dev = {x["id"]: x for x in train.rows(root / "dev.jsonl")}
        tokens = {x["id"]: x for x in train.rows(root / "tokens.jsonl")}
        self.assertEqual((len(set(fit)), len(pool), len(dev)), (128, 420, 140))
        self.assertEqual(set(tokens), pool.keys() | dev.keys())
        self.assertLess(set(fit), pool.keys())
        self.assertFalse({i.split("||")[0] for i in pool} & {i.split("||")[0] for i in dev})
        def current(r):
            return r["public"][1]["content"].splitlines()[1]
        self.assertFalse({current(r) for r in pool.values()} & {current(r) for r in dev.values()})
        for k in fit:
            x, trace = pool[k], tokens[k]
            self.assertEqual(prompt(x["public"]), trace["prompt"])
            self.assertEqual(encode(x["content"]) + [151645], trace["target"])
            self.assertLessEqual(len(trace["target"]), 320)
            self.assertLessEqual(len(trace["prompt"]) + 384, 32768)

    def test_packaged_views(self):
        directory = os.environ.get("V4_MATERIALS")
        if not directory:
            self.skipTest("Set V4_MATERIALS to the frozen teacher materials directory")
        root = Path(directory)
        manifest = train.read(root / "manifest.json")
        self.assertEqual(manifest["fit"], train.sha(root / "fit.jsonl"))
        all_rows = train.rows(root / "fit.jsonl")
        for arm in "ABCDE":
            fit, dev = train._inputs(root, arm, False)
            self.assertEqual((fit[:4], dev[:4]), train._inputs(root, arm, True))
            self.assertEqual(len(dev), 140)
            self.assertTrue(all(set(x) == {"public", "id", "prediction"} for x in dev))
            for row, source in zip(fit, all_rows, strict=True):
                self.assertEqual(set(row["teachers"]), set() if arm == "A" else {arm})
                self.assertEqual(learn.teacher(row, arm), learn.teacher(source, arm))
                if arm == "B":
                    self.assertEqual(row["public"], row["teachers"]["B"])
                if arm in "CE":
                    self.assertNotEqual(row["public"], row["teachers"][arm])
        bad = copy.deepcopy(all_rows[0])
        bad["teachers"]["B"] = bad["teachers"]["E"]
        with self.assertRaises(AssertionError):
            learn.teacher(bad, "B")


if __name__ == "__main__":
    unittest.main()
