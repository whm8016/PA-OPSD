"""No historical answer or label content is displayed by these tests."""
import unittest
from unittest.mock import patch
from . import __main__ as h


class TestIsolation(unittest.TestCase):
    def test_paths(self):
        self.assertNotEqual(h.folder("lock01").parent, h.stage("lock01").parent)
        self.assertEqual(h.TOTAL,18)
        self.assertEqual(len(h.JOBS),4)
        for n in ("../lock04","../tutor_agree20","D:/x","x/y"):
            with self.assertRaises(ValueError):
                h.folder(n)

    def test_new_and_reuse(self):
        def record(n,q,s):
            return dict(group="demo",ix=n,ordinal=n+1,q=q,answer=s,calculation="1",question="q")
        old={h.bind_hash("a","one"):{"q":"a"}}
        occ=[record(0,"a","one"),record(1,"a","two"),record(2,"a","two"),record(3,"b","one")]
        page,idx=h.create(occ,old,h.SHUFFLE)
        self.assertEqual(len(page),2)
        self.assertIsNone(idx[0]["j"])
        self.assertEqual(idx[1]["j"],idx[2]["j"])
        self.assertIsNotNone(idx[3]["j"])
        for x in page:
            self.assertEqual(set(x),{"j","question","answer","calculation"})
        labels=[{k:r[k] for k in ("key","q","j")} for r in (idx[1],idx[3])]
        with patch.object(h,"N",1):
            result=h.check_labels(old,labels,idx)
            self.assertEqual(result,{"occurrences":4,"historical_unique":3,"reused":1,"new":2})
            with self.assertRaises(AssertionError):
                h.check_labels(old,labels[:1],idx)
            with self.assertRaises(AssertionError):
                h.check_labels(old,labels+[labels[1]],idx)

    def test_bound_primary(self):
        self.assertEqual(len(h.base()),214)
        self.assertEqual(h.sha(h.stage("lock03")/"locked.json"),h.ANCHOR_SHA)
