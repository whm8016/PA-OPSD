"""Local-only checks for the 450-event, four-arm stem probe."""
from pathlib import Path
import unittest
from scripts.experiments.v4_opsd128 import natural_probe as n, natural_probe_verify as v


class TestStemProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.s,cls.links,cls.tests=v.inventory(
            Path("outputs/pa_opsd/v4_opsd128_20261224_r1/materials03/fit.jsonl"))

    def test_no_metadata_or_alternatives(self):
        flags={k:sum(t[k] for t in self.tests.values()) for k in ("image","option_removed","ambiguous")}
        self.assertEqual(flags,dict(image=201,option_removed=124,ambiguous=6))
        self.assertEqual(sum(t["right"] for t in self.tests.values()),313)
        for t in self.tests.values():
            prefix=t["prefix"]
            self.assertTrue(prefix.endswith("你当时答"))
            for item in ["学情记录","A: ","题号","结果:","知识点:",t["old"],"image_","question_","<|","答：",*n.OMIT.values()]:
                self.assertNotIn(item,prefix)

    def test_label_cannot_change_prefix(self):
        template="[12]\n单选: 小明有多少颗糖？ question_12-image_0\nA: 12; B: 13\n知识点: 加减\n时间: 2026-01-01\n结果: "
        a,b=(n.extract(template+label) for label in ("正确","错误"))
        self.assertEqual(a,b)
        self.assertEqual(a["stem"],"小明有多少颗糖？")

    def test_every_link_replay_and_forgery(self):
        batches=n.schedule(self.p,self.s,self.links,"full")
        outputs=[]
        for j,batch in enumerate(batches):
            for h,s in batch:
                seq=self.p[h]+self.s[s]
                outputs.append(dict(batch=j,chat=h,suffix=s,links=self.links[h,s],
                                    tokens=n.bind(seq),length=len(seq),logits=[1.,0.]))
        margins,report=v.replay(self.p,self.s,self.links,"full",outputs,[])
        self.assertEqual(len(margins),1800)
        self.assertEqual(report["n"],0)
        outputs[0]["tokens"]="forged"
        with self.assertRaises(AssertionError):
            v.replay(self.p,self.s,self.links,"full",outputs,[])

    def test_reused_key_labels_agree(self):
        for keys in self.links.values():
            self.assertEqual(len({self.tests[i,k]["prefix"] for i,k,a in keys}),1)
            self.assertEqual(len({self.tests[i,k]["id"] for i,k,a in keys}),1)
        self.assertEqual(len(n.schedule(self.p,self.s,self.links,"cache")),83)

    def test_direct_and_cached_tiny_qwen(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                net=Qwen2ForCausalLM(Qwen2Config(vocab_size=32666,hidden_size=32,
                    intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
                    num_key_value_heads=2,head_dim=8,pad_token_id=0,bos_token_id=1,eos_token_id=2)).eval()
                p={"a":[2,3,4],"b":[2,8,10,3,4]}
                s={"c":[5,7,9,5],"d":[9,10]}
                batch=[("a","c"),("a","d"),("b","d"),("b","c")]
                with torch.inference_mode():
                    full=n.predict(net,p,s,batch,"full","cpu",0)
                    cached=n.predict(net,p,s,batch,"cache","cpu",0)
                self.assertTrue(torch.allclose(torch.tensor(full),torch.tensor(cached),atol=1e-6,rtol=0.))
        finally:
            torch.set_num_threads(old_threads)


if __name__=="__main__":
    unittest.main()
