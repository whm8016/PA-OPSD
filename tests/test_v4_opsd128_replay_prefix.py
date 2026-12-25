"""CPU-only invariants for the conditional E rollout replay. No writes, models or network."""
import hashlib
import importlib.util
import io
import unittest
from pathlib import Path
import numpy as np

from scripts.experiments.v4_opsd128 import replay_prefix as rp
from scripts.experiments.v4_opsd128 import replay_prefix_gpu as device
from scripts.experiments.v4_opsd128 import replay_prefix_verify as verify
from scripts.experiments.tutor_evolve20.lesson import engine,encode

ROOT=Path("outputs/pa_opsd/v4_opsd128_20261224_r1")


class ReplayPrefixAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel,_=rp.panel(ROOT)

    def test_coverage_first_and_unmatched(self):
        data=self.panel
        self.assertEqual(len(data),128)
        self.assertEqual(sum(len(x["hits"]) for x in data),80)
        self.assertEqual(sum(x["hit"] for x in data),79)
        self.assertEqual(sum(x["n"] for x in data),18031)
        self.assertEqual(sum(len(x["excluded"]) for x in data),1)
        self.assertEqual(data[57]["excluded"][0]["phrase"],"算错")
        self.assertEqual(data[99]["pos"],27)
        self.assertEqual([x["pos"] for x in data[99]["hits"]],[27,102])
        for i,x in enumerate(data,1):
            self.assertEqual(x["i"],i)
            if not x["hit"]:
                self.assertEqual((x["pos"],x["read_pos"],x["prefix"]),(None,0,""))
            else:
                self.assertEqual(x["prefix"],engine().decode(x["tokens"][:x["pos"]]))
                self.assertEqual(x["target"],x["tokens"][x["pos"]])
                self.assertIn(x["target"],rp.LABELS)

    def test_nonminimal_sampling_keeps_exact_prefix_106(self):
        x=self.panel[105]
        self.assertEqual(x["pos"],35)
        self.assertEqual(x["tokens"][32:37],[33872,56568,99590,32664,34187])
        self.assertNotEqual(x["tokens"][:35],encode(x["prefix"]))
        self.assertEqual([x["i"] for x in self.panel if x["noncanonical_prefix"]],[106])

    def test_merged_not_expanded(self):
        z={1:"答对",2:"做",3:"题",32664:"对",28726:"错"}
        decoder=lambda a:"".join(z[k] for k in a)
        x=rp.select([1,2,28726],"答对做错",decoder)
        self.assertEqual(x["pos"],2)
        self.assertEqual(x["phrase"],"做错")
        self.assertEqual(x["excluded"],[dict(char_pos=1,phrase="答对")])
        y=rp.select([1,3],"答对题",decoder)
        self.assertFalse(y["hit"])
        self.assertIsNone(y["pos"])

    def test_shift_and_teacher_input_mutation(self):
        x=self.panel[105]
        for a in rp.ARMS:
            p=x["prompts"][a]; s=x["tokens"]; j=x["read_pos"]
            r={k:x[k] for k in ("i","id","pos","read_pos","hit","n","samples_sha","prefix_sha")}
            r.update(arm=a,labels=[*rp.LABELS,s[j]],absolute=len(p)-1+j,teacher_offset=len(p)-1,
                     prompt=rp.bind(p),input=rp.bind(p+s[:-1]),prefix_input=rp.bind(p+s[:j]))
            verify.check_identity(x,r,a)
            for bad in (dict(absolute=len(p)+j),dict(prompt="bad"),
                        dict(input=rp.bind(p+s)),dict(prefix_input=rp.bind(p+encode(x["prefix"])))):
                with self.assertRaises(AssertionError):
                    verify.check_identity(x,{**r,**bad},a)

    def test_lossless_archive_and_full_probability(self):
        import torch
        original=torch.linspace(-16.3,12.9,193)
        for t in (original,original.half(),original.bfloat16(),original.half().float(),original.bfloat16().float()):
            fmt,raw=device.lossless(t)
            x=verify.decode(raw,fmt)
            self.assertTrue(np.array_equal(x.view(np.uint32),t.float().numpy().view(np.uint32)))
        self.assertEqual(device.lossless(original)[0],"float32")
        self.assertEqual(device.lossless(original.bfloat16().float())[0],"bfloat16")
        rng=np.random.default_rng(42)
        x=rng.normal(size=verify.VOCAB).astype("<f4")
        p,logz=verify.probabilities(x)
        labels=[*rp.LABELS,103]
        data=x.tobytes()
        r=dict(format="float32",dtype="float32",bytes=len(data),offset=0,sha=hashlib.sha256(data).hexdigest(),
               labels=labels,logits=x[labels].tolist(),probs=p[labels].tolist(),mass=1.,logsumexp=logz,argmax=int(p.argmax()))
        _,probs=verify.unpack(io.BytesIO(data),r)
        self.assertAlmostEqual(probs.sum(),1.)
        self.assertLess(probs[rp.LABELS[0]]+probs[rp.LABELS[1]],.001)
        with self.assertRaises(AssertionError):
            verify.unpack(io.BytesIO(data[:-1]),r)

    def test_actual_forward_kl_gradient_cancellation(self):
        import torch
        helper=ROOT/"E_full01_gpu/payload/prior.py"
        self.assertEqual(rp.sha(helper),rp.read(ROOT/"E_full01_gpu/payload/bind.json")["sha"]["prior.py"])
        spec=importlib.util.spec_from_file_location("archived_prior",helper)
        prior=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prior)
        generator=torch.Generator().manual_seed(42)
        n,k,j=17,23,11
        z1,z2=[torch.randn(n,k,generator=generator) for _ in range(2)]
        expected=verify.direct_change(verify.probabilities(z1[j].numpy())[0],verify.probabilities(z2[j].numpy())[0],n)
        for _ in range(2):
            student=torch.randn(n,k,generator=generator,requires_grad=True)
            grads=[]
            for teacher in (z1,z2):
                loss=.5/4*prior.forward_kl(student,teacher)
                grads.append(torch.autograd.grad(loss,student)[0][j])
            np.testing.assert_allclose((grads[0]-grads[1]).numpy(),expected,rtol=2.e-5,atol=1.e-9)
        self.assertAlmostEqual(float(expected.sum()),0.)

    def test_first_step_and_group_sign(self):
        x=self.panel[3]
        z=np.zeros(verify.VOCAB,dtype=np.float32)
        w=z.copy()
        w[rp.LABELS[0]]=13.
        ps={arm:(z,verify.probabilities(z)[0]) for arm in "BCD"}
        ps["E"]=(w,verify.probabilities(w)[0])
        result=verify.event_metrics(x,ps)
        self.assertLess(result["E-B_dg_right"],0.)
        self.assertGreater(result["E-B_dg_wrong"],0.)
        self.assertLess(result["E-B_dg_gap"],0.)
        self.assertEqual(verify.summarize([result])["teacher_differences"]["E-B"]["descent_favors_correct_vs_other_teacher"],1)


if __name__=="__main__":
    unittest.main()
