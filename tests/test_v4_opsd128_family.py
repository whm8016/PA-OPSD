"""Offline full-vocabulary and two-panel regression checks, CPU tensors only."""
import importlib.util
import json
import math
from types import SimpleNamespace
import unittest
from scripts.experiments.v4_opsd128 import family_dispatch as job
from scripts.experiments.v4_opsd128 import family_verify as verify
from scripts.experiments.v4_opsd128 import family_report as report

f=job.f
ROOT=job.cli.B/f.d.RUN


def synthetic(labels,scores):
    """Preserve two old logits. The other values are deliberately artificial, in memory only."""
    ids=[x["id"] for x in labels]
    z=list(scores)+[scores[0]+1.,4.,3.,2.,1.,.5]+[0.]*(len(ids)-8)
    tops=sorted(zip(ids[:8],z[:8]),key=lambda p:(-p[1],p[0]))+[(0,0.),(1,0.)]
    den=math.fsum(math.exp(x) for x in z[:8])+f.VOCAB-8
    return dict(logits=z,probs=[math.exp(x)/den for x in z],logsumexp=math.log(den),
        prob_sum=1.,top_ids=[i for i,x in tops],top_logits=[x for i,x in tops],
        top_probs=[math.exp(x)/den for i,x in tops],
        top_ties=sum(x==tops[0][1] for i,x in tops),at_or_above_tenth=f.VOCAB)


@unittest.skipUnless((ROOT/"devRead01/manifest.json").is_file(),"requires archived payloads")
class FamilyInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files,cls.spec,cls.data,cls.links=job.files_and_spec(ROOT)

    def test_full_coverage(self):
        self.assertEqual(len(self.links),1734)
        self.assertEqual({tuple(x) for v in self.links.values() for x in v},
            {(*k,a) for k in f.n.events(f.n.rows(self.files["fit.jsonl"])) for a in "BCDE"})
        self.assertEqual(sum(map(len,self.data["dev"]["batches"])),524)
        self.assertEqual(f.n.bind(self.data),job.TOKEN_HASH)
        if (ROOT/"devRead01/exit.txt").is_file():
            job.require_previous(ROOT,self.data)

    def test_multichar_tokens(self):
        self.assertEqual(job.encode("答错了"),[99590,106670])
        self.assertEqual(job.encode("答对了"),[99590,32664,34187])
        self.assertEqual(job.encode("答过了"),[99590,102346])
        self.assertEqual(len(self.spec["labels"]),83)
        self.assertEqual([(x["id"],x["text"]) for x in self.spec["labels"][:8]],f.CORE)
        self.assertEqual({x["text"] for x in self.spec["labels"] if x["text"].startswith("错")},
                         {"错","错误","错了","错过","错过了"})

    def test_full_partition_and_invalid_probabilities(self):
        labels=self.spec["labels"]
        r=synthetic(labels,[20.,15.])
        names={str(i):job.decode(i) for i in r["top_ids"]}
        verify.verify_probability(r,labels)
        x=verify.fm.readout(r,names)
        self.assertGreater(x["single"],0.)
        self.assertLess(x["main"],0.)
        self.assertLess(x["extended"],x["main"])
        self.assertGreater(x["positive"],x["main"])
        self.assertEqual(x["top_class"],"wrong")
        bad=r["probs"][:]
        bad[3]=.9
        for mutation in (dict(probs=bad),dict(top_ids=r["top_ids"][::-1]),dict(logsumexp=17.)):
            with self.assertRaises(AssertionError):
                verify.verify_probability(dict(r,**mutation),labels)

    @unittest.skipUnless((ROOT/"devRead01/exit.txt").is_file(),"needs completed prior two-token job")
    def test_end_to_end_synthetic_replay(self):
        labels=self.spec["labels"]
        groups,empty=verify.metadata(self.files)
        old=verify.previous(ROOT)
        prior={k:iter(rows) for k,rows in old.items()}
        records=[]
        for ref in verify.expected(self.data,self.links):
            row=next(prior[ref["task"]])
            records.append(dict(**ref,**synthetic(labels,row["logits"])))
        names={str(i):job.decode(i) for i in records[0]["top_ids"]}
        linked,diffs=verify.replay(self.data,self.links,records,old,labels,names)
        self.assertEqual(diffs,[])
        controls=verify.assemble(groups,empty,linked)
        self.assertEqual(len(controls),12)
        stats=dict(replay=dict(total=4878,same=4878,different=0,max_abs=0,changed=0))
        for task,arms in (("natural","BCDE"),("dev","SABCDE")):
            stats[task],pairs,_=verify.fm.panel(groups[task],arms,task,draws=10)
            self.assertEqual(len(pairs),38)
            self.assertTrue(all(x["main"]<0 for v in groups[task] for x in v["scores"].values()))
        self.assertEqual(stats["natural"]["clear"]["people"],98)
        self.assertEqual(stats["dev"]["clear"]["people"],110)
        self.assertEqual(stats["dev"]["all"]["by_result"]["wrong"]["n"],176)
        self.assertEqual(stats["natural"]["all"]["by_result"]["wrong"]["n"],137)
        text=report.render(json.loads(json.dumps(stats,allow_nan=False)),"synthetic")
        self.assertIn("522 条",text)
        self.assertIn("450 条",text)
        self.assertIn("P(错了)",text)
        with self.assertRaises(AssertionError):
            verify.replay(self.data,self.links,[dict(records[0],batch=1)]+records[1:],old,labels,names)


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch CPU library unavailable")
class FamilyReadout(unittest.TestCase):
    def test_full_softmax_and_causal_position(self):
        import torch
        ids=[k for k,_ in f.CORE]
        bank=torch.zeros((2,1,f.VOCAB),dtype=torch.bfloat16,device="cpu")
        bank[:,0,32664]=6
        bank[:,0,106670]=7
        bank[:,0,28726]=1
        bank[:,0,38182]=7
        bank[1,0,-1]=10
        calls=[]
        def model(**kw):
            calls.append(kw)
            self.assertEqual(kw["input_ids"].tolist(),[[1,2,3],[99,4,3]])
            self.assertEqual(kw["position_ids"].tolist(),[[0,1,2],[0,0,1]])
            self.assertEqual(kw["attention_mask"].tolist(),[[1,1,1],[0,1,1]])
            self.assertIsNone(kw["past_key_values"])
            self.assertFalse(kw["use_cache"])
            return SimpleNamespace(logits=bank)
        records,dtype=f.predict(model,{"a":[1,2],"b":[4]},{"c":[3]},
            [("a","c"),("b","c")],99,ids,"cpu")
        self.assertEqual(len(calls),1)
        self.assertEqual(dtype,"torch.bfloat16")
        self.assertEqual(records[0]["top_ids"][:4],[38182,106670,32664,28726])
        self.assertEqual(records[0]["top_ties"],2)
        self.assertEqual(records[1]["top_ids"][0],f.VOCAB-1)
        self.assertGreater(records[0]["logits"][0],records[0]["logits"][1])
        self.assertLess(records[0]["probs"][0],records[0]["probs"][2])
        for row,r in enumerate(records):
            den=float(torch.exp(bank[row,0].double()).sum())
            self.assertAlmostEqual(r["probs"][2],math.exp(7)/den,places=6)
            self.assertAlmostEqual(r["logsumexp"],math.log(den),places=4)
            self.assertLess(sum(r["probs"]),.05)

    def test_invalid_logits(self):
        import torch
        z=torch.zeros((1,f.VOCAB),device="cpu")
        z[0,0]=float("nan")
        with self.assertRaises(AssertionError):
            f.compact(z,[32664])


if __name__=="__main__":
    unittest.main()
