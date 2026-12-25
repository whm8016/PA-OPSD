"""Synthetic boundaries for post-fit and agreement reporting."""
import copy
import json
import unittest
import numpy as np

from scripts.experiments.tutor_harness20.fit_review import history_difference
from scripts.experiments.tutor_harness20.fit_cues import mentions
from scripts.experiments.tutor_harness20.weights_review import effective
from scripts.experiments.tutor_agree20.sensitivity import aggregate
from scripts.experiments.tutor_agree20_history.compare import first_inputs, sklearn_audit


def make_messages(contents):
    card=json.dumps({"正确数":1,"可引用历史":contents},ensure_ascii=False)
    return [{"role":"system","content":"a"},
            {"role":"user","content":"题面\n学情记录\n"+card+"\n预测诊断：d\n备注"}]


class ReportingTest(unittest.TestCase):
    def setUp(self):
        right="[1]\n1+2\n时间: 1\n结果: 正确"
        wrong="[2]\n2+3\n时间: 2\n结果: 错误"
        r="[1]\n时间: 1\n结果: 正确"
        w="[2]\n时间: 2\n结果: 错误"
        self.examples={"joint":make_messages([right,wrong]),
                       "select":make_messages([right,w]),"brief":make_messages([r,w])}

    def test_independent_card_invariance(self):
        out=history_difference(self.examples,"1")
        self.assertEqual((out["select_removed_wrong"],out["brief_removed_correct"]),(1,1))
        for key,old,new in [("brief","结果: 正确","结果: 错误"),("select","时间: 2","时间: 3"),
                            ("brief","备注","新备注"),("select","题面","别的题")]:
            changed=copy.deepcopy(self.examples)
            x=changed[key][1]
            x["content"]=x["content"].replace(old,new)
            with self.assertRaises(AssertionError):
                history_difference(changed,"1")

    def test_cannot_select_wrong(self):
        with self.assertRaises(AssertionError):
            history_difference(self.examples,"2")

    def test_sensitivity(self):
        ref={i:dict(first="P",mixed="P") for i in range(86)}
        arm=copy.deepcopy(ref)
        arm[1]["first"]="E"
        out=aggregate(arm,ref)
        self.assertEqual(out["sign"]["E"],"lost")
        self.assertEqual(out["first"]["P"]["delta"],-1)
        self.assertEqual(out["mixed"]["P"]["delta"],0)

    def test_historical_boundary(self):
        self.assertNotIn("dkpluslabels01",[f.parent.name for f in first_inputs(False)])
        self.assertEqual([f.parent.name for f in first_inputs(True)][-2:],["livelabels01","dkpluslabels01"])
        self.assertEqual(len(first_inputs(True)),10)
        stats=sklearn_audit([("En","En"),("Pn","Un"),("Dc","Dc"),("Un","Pn")])
        self.assertEqual(stats["error"]["kappa"],1)
        self.assertEqual(stats["main"]["matches"],2)

    def test_teacher_selection_is_not_reference_content(self):
        f=mentions("[3] [2] [4] 【5】 [1] [1]", "3", "1", {"1","2","4"}, {"1","2"})
        self.assertEqual(f["qids"],["1","2","4","5"])
        self.assertTrue(f["selected"] and f["other_success"] and f["card_wrong"] and f["outside"])

    def test_effective_matches_full_products(self):
        rng=np.random.default_rng(42)
        a,b,aa,bb=(rng.normal(size=s) for s in ((3,8),(7,3),(3,8),(7,3)))
        self.assertAlmostEqual(effective(a,b,aa,bb,2),np.linalg.norm(2*(b@a-bb@aa)))
        self.assertEqual(effective(a,b,a,b,2),0.0)
