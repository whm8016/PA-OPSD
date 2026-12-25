"""CPU fixture checks only. No generation, remote API, or GPU calls."""
from copy import deepcopy
import json
import unittest

from scripts.experiments.v4_opsd128 import dev_readout as d
from scripts.experiments.v4_opsd128 import dev_readout_dispatch as launch
from scripts.experiments.v4_opsd128 import dev_readout_verify as verify
from scripts.experiments.tutor_evolve20.lesson import prompt,encode


@unittest.skipUnless(launch.DEV.exists(),"requires local archived public V4 cards")
class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=launch.B/d.RUN
        cls.dev=d.n.rows(launch.DEV)
        cls.events,cls.empty=d.inventory(cls.dev)
        cls.p,cls.s,cls.b=d.build(cls.dev,prompt,encode)
        cls.returned=json.loads(json.dumps(dict(prompts=cls.p,suffixes=cls.s,batches=cls.b)))
        cls.records=[]
        for arm in d.ARMS:
            for j,b in enumerate(cls.b):
                for i,k in b:
                    seq=cls.p[i]+cls.s[k]
                    z=[1.,0.] if arm=="E" else [0.,0.] if arm=="D" else [0.,1.]
                    cls.records.append(dict(arm=arm,batch=j,key=k,tokens=d.n.bind(seq),length=len(seq),logits=z))

    def test_inventory_and_order(self):
        self.assertEqual(self.empty,[21,116])
        self.assertEqual(len(self.events),522)
        self.assertEqual(len({x["id"] for x in self.events}),138)
        self.assertEqual(sum(x["clear"] for x in self.events),281)
        self.assertEqual(sum(x["ambiguous"] for x in self.events),10)
        self.assertEqual(sum(x["image"] for x in self.events),189)
        self.assertEqual(sum(x["same_time"] for x in self.events),73)
        self.assertEqual([k for b in self.b for _,k in b],
            [f"{x['index']}.{x['pos']}" for x in self.events]+["21.0","116.0"])
        self.assertEqual(len(self.b),66)
        self.assertEqual(max(len(self.p[i])+len(self.s[k]) for b in self.b for i,k in b),1650)
        for x in self.events:
            self.assertNotIn(x["old"],x["prefix"])
            self.assertNotIn("结果:",x["prefix"])
            self.assertTrue(x["prefix"].endswith("你当时答"))
        conflicting=[x for x in self.events if x["index"]==118 and x["ambiguous"]]
        self.assertEqual(len({x["right"] for x in conflicting}),2)
        self.assertEqual(len({x["prefix"] for x in conflicting}),1)
        self.assertFalse(any(x["clear"] for x in conflicting))

    def test_changed_input_or_boundary_rejected(self):
        dev=deepcopy(self.dev)
        dev[0]["public"][1]["content"]+=" extra"
        with self.assertRaises(AssertionError):
            d.inventory(dev)
        with self.assertRaises(AssertionError):
            d.build(self.dev,prompt,lambda t:encode(t)+[1])

    def test_full_synthetic_replay_and_ties(self):
        events,controls=verify.replay(self.dev,self.returned,self.records)
        self.assertEqual([x["index"] for x in controls],self.empty)
        report,pairs=verify.summary(events,draws=10)
        self.assertEqual(report["arms"]["E"]["wrong"]["prefer_right"],176)
        self.assertEqual(report["arms"]["D"]["wrong"]["tie"],176)
        self.assertEqual(report["arms"]["B"]["wrong"]["prefer_wrong"],176)
        self.assertEqual(report["arms"]["S"]["right"]["prefer_wrong"],346)
        self.assertEqual(len(pairs),38)
        self.assertEqual(report["same_diagnosis"]["n"],18)
        delta=report["by_result"]["wrong"]["E_minus"]["B"]
        self.assertEqual(delta["student"]["margin_ci95"],[2.,2.])
        self.assertEqual(delta["old_question"]["prefer_right_rate_ci95"],[1.,1.])
        self.assertEqual(delta["to_right"],176)

    def test_corrupt_row_rejected(self):
        for patch in ({"arm":"E"},{"batch":1},{"tokens":"bad"},{"logits":[float("nan"),2.]},
                      {"key":"21.0"},{"logits":[0.]}):
            with self.subTest(patch=patch), self.assertRaises(AssertionError):
                verify.replay(self.dev,self.returned,[dict(self.records[0],**patch)]+self.records[1:])

    def test_signatures_and_public_payload(self):
        self.assertEqual(launch.public_files(self.root)["dev.jsonl"],launch.DEV)
        arms=d.ARMS if (self.root/"traceD01/verified.json").is_file() else "SABCE"
        weights={a:launch.signature(self.root,a) for a in arms}
        self.assertEqual(len({m["sha"] for m in weights.values()}),len(arms))
        with self.assertRaises(AssertionError):
            d.check_disk(launch.B,"S",dict(weights["S"],sha="0"*64))


if __name__=="__main__":
    unittest.main()
