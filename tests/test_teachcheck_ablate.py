"""CPU-only unit checks. No model loading, optimizer steps or API calls."""
import copy
import unittest
from pathlib import Path

import torch

from scripts.experiments.teachcheck import ablate as a
from scripts.experiments.main24.learn import forward_kl, traced
from scripts.experiments.core26.learn import ce_value, check_ce


class SampleStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.student = torch.nn.Parameter(torch.ones(()))
        self.snapshot = torch.nn.Parameter(torch.ones(()), requires_grad=False)
        self.active_adapter = "default"

    def set_adapter(self, key):
        self.student.requires_grad_(key == "default")
        self.snapshot.requires_grad_(key == "snapshot")
        self.active_adapter = key

    def forward(self, input_ids, logits_to_keep):
        return torch.zeros(logits_to_keep, 8)


class TestAblation(unittest.TestCase):
    def test_arm_views_and_pinned_text(self):
        path = Path("outputs/pa_opsd/reliable128_20261221_r1/final01/fit.jsonl")
        if not path.exists():
            self.skipTest("Local frozen cohort not installed")
        self.assertEqual(a._sha(path), a.FIXED)
        xs = a._rows(path)
        self.assertEqual(len(xs), 128)
        for row in xs:
            before = copy.deepcopy(row)
            self.assertIsNone(a.teacher(row, "A"))
            self.assertIs(a.teacher(row, "B"), row["public"])
            self.assertIs(a.teacher(row, "C"), row["teacher"])
            self.assertIs(a.teacher(row, "D"), row["teacher"])
            self.assertEqual(before, row)
        xs[0]["teacher"] = xs[1]["teacher"]
        with self.assertRaises(AssertionError):
            a.teacher(xs[0], "C")

    def test_frozen_adapter_only_for_d_sampling(self):
        model = SampleStub()
        calls = []
        def sample(net, tok, ps, budget, disable):
            calls.append((net.active_adapter, net.student.requires_grad, net.snapshot.requires_grad,
                          budget, disable))
            return [[5]] * len(ps)
        for arm in "ABCD":
            self.assertEqual(a._sample(model, None, [[1]]*4, arm, sample),
                             ([None]*4 if arm == "A" else [[5]]*4))
            self.assertTrue(model.student.requires_grad)
            self.assertFalse(model.snapshot.requires_grad)
        self.assertEqual(calls, [("default",True,False,192,False)]*2
                         + [("snapshot",False,False,192,False)])
        with self.assertRaises(ZeroDivisionError):
            a._sample(model, None, [[1]]*4, "D", lambda *args:1/0)
        self.assertEqual(model.active_adapter, "default")
        self.assertTrue(model.student.requires_grad)
        self.assertFalse(model.snapshot.requires_grad)

    def test_causal_shift_guard(self):
        def f(net, p, s):
            return net(input_ids=torch.tensor([p+s[:-1]]), logits_to_keep=len(s))
        def wrong(net, p, s):
            return net(input_ids=torch.tensor([p+s]), logits_to_keep=len(s))
        model = SampleStub()
        traced(f, model, [1,2], [3,4], "default")
        with self.assertRaises(AssertionError):
            traced(wrong, model, [1,2], [3,4], "default")
        self.assertFalse(model._forward_pre_hooks)

    def test_initial_public_teacher_can_give_zero_kl(self):
        g = torch.Generator().manual_seed(7)
        for dtype in (torch.bfloat16, torch.float32):
            for same in (True,False):
                z = torch.randn(41,113,generator=g,dtype=dtype,requires_grad=True)
                t = z.detach().clone() if same else torch.randn(41,113,generator=g,dtype=dtype)
                loss = forward_kl(z, t)
                (loss*.5/4).backward()
                check = a._check_kl(z,t)
                self.assertEqual(len(check["kl_gradient"]),41)
                if same:
                    self.assertEqual(loss.item(),0.)
                else:
                    self.assertGreater(min(check["kl_gradient"]),0)
                    z.grad[:8].mul_(3.)
                    with self.assertRaises(AssertionError):
                        a._check_kl(z,t)

    def test_near_zero_public_kl_with_real_vocab_width(self):
        g = torch.Generator().manual_seed(42)
        for eps in (0.,1e-5):
            z = (torch.randn(33,152064,generator=g,dtype=torch.bfloat16)*4).requires_grad_()
            t = z.detach() + torch.randn(z.shape,generator=g,dtype=z.dtype)*eps
            (forward_kl(z,t)*.125).backward()
            info = a._check_kl(z,t)
            self.assertLess(info["kl_error_abs"],info["kl_floor"])
            if eps == 0:
                self.assertEqual(info["kl_expected_norm"],0.)
            z.grad[0,0] = .001
            with self.assertRaises(AssertionError):
                a._check_kl(z,t)

    def test_ce_scale_and_eos(self):
        g = torch.Generator().manual_seed(7)
        for weight in (1.,.5):
            z = torch.randn(10,17,generator=g,requires_grad=True)
            target = torch.arange(10)
            mask = [1]*10
            (ce_value(z,target,mask)*weight/4).backward()
            err, norms = check_ce(z,target,mask,4,weight)
            self.assertLess(err,.012)
            self.assertGreater(min(norms),0)
            z.grad[-1].zero_()
            with self.assertRaises(AssertionError):
                check_ce(z,target,mask,4,weight)
