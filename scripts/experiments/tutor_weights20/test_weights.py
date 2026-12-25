import math
from pathlib import Path
import unittest

import numpy as np

from .__main__ import GROUPS, ROOT, effective, rows, sha, signed, summarise


class Check(unittest.TestCase):
    def test_low_rank_identity(self):
        rng=np.random.default_rng(42)
        for n,m,r in ((6,7,2),(13,5,4)):
            a,a0=(rng.normal(size=(r,n)) for _ in range(2))
            b,b0=(rng.normal(size=(m,r)) for _ in range(2))
            self.assertAlmostEqual(effective(a,b,a0,b0,2),np.linalg.norm(2*(b@a-b0@a0)))
            self.assertEqual(effective(a,b,a,b,2),0.0)
            self.assertAlmostEqual(effective(a,b,a+1e-7,b-1e-7,2),np.linalg.norm(2*(b@a-(b-1e-7)@(a+1e-7))))

    def test_count_and_reduce(self):
        x=[dict(size=4,a_changed=0,b_changed=2,raw_squared=4,effective_l2=3,abs_error=0.1),
           dict(size=8,a_changed=1,b_changed=3,raw_squared=5,effective_l2=4,abs_error=0.2)]
        s=summarise(x)
        self.assertEqual((s["projections"],s["tensors"],s["scalars"],s["changed"]),(2,3,12,6))
        self.assertEqual((s["raw_l2"],s["effective_l2"],s["max_abs_error"]),(3,5,0.2))

    def test_scope_and_payload_invariants(self):
        p=ROOT/"audit01"
        signed(p,"complete.json")
        data=rows(p/"summary.jsonl")
        self.assertEqual([x["group"] for x in data],list(GROUPS))
        self.assertEqual(len({r["sha"] for r in data}),17)
        sources=set()
        for r in data:
            path=Path(r["source"])
            script=path/"payload/original.py"
            sources.add(sha(script))
            text=script.read_text("utf-8-sig")
            for pattern in ("if i == 0:","torch.equal(before, tr.frozen(model, t, s).cpu())",
                            "student.float() - op.logits(model, p, s).cpu().float()","base_equal=True",
                            "torch.equal(before, op.logits(model, p, seq))"):
                self.assertIn(pattern,text)
            self.assertEqual(r["tensors"],392)
            self.assertEqual(r["projections"],196)
            self.assertEqual(r["teacher_nonzero_gradients"],0)
            self.assertEqual(r["teacher_equal_steps"],32)
            self.assertEqual(r["sha"],sha(path/"result/adapter/adapter_model.safetensors"))
            z=rows(p/(r["group"]+".jsonl"))
            self.assertAlmostEqual(r["effective_l2"],math.sqrt(sum(y["effective_l2"]**2 for y in z)))
        self.assertEqual(len(sources),3)
