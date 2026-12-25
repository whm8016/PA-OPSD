import unittest

from scripts.experiments.tutor_loss20 import natural as op


class SecondReading(unittest.TestCase):
    def test_people_do_not_depend_on_answer_order(self):
        context=[{"pid": n,"other": "untouched"} for n in range(116)]
        deck=[{"pid": n, "key":f"{n}-{i}", "text":"example"} for n in range(116) for i in (1,2)]
        a,aa=op.draw(deck,context)
        b,bb=op.draw(deck[::-1],context[::-1])
        self.assertEqual(aa,bb)
        self.assertEqual(len(a),48)
        self.assertEqual([x['key'] for x in a],[x['key'] for x in b[::-1]])
        self.assertTrue(all(p in {"index","key","pid","text"} for x in a for p in x))
        with self.assertRaises(AssertionError):
            op.draw(deck[:-1],context)
        deck[-1]["pid"]=0
        with self.assertRaises(AssertionError):
            op.draw(deck,context)

    def test_quotes_and_index_must_match(self):
        d=[dict(index=1,key='a',pid=4,text='之前那道题要找三角形')]
        line="1\tV\t三角形\t旧题题意相同"
        self.assertEqual(op.decide(d,line)[0]["code"],"V")
        for item in ("2\tV\t三角形\t旧题题意相同","1\tN\t磁铁\t找不到原文","1\tB\t那道题\t编码无效"):
            with self.assertRaises(AssertionError):
                op.decide(d,item)

    def test_agreement_preserves_positive_direction(self):
        data=op.consistency([True,True,False,False],[True,False,False,False])
        self.assertEqual(data["matrix"],[[1,1],[0,2]])
        self.assertAlmostEqual(data["kappa"],.5)
        self.assertIsNone(op.consistency([False],[False])["kappa"])
        with self.assertRaises(AssertionError):
            op.consistency([True],[True,False])

    def test_match_by_content_keys_preserves_two_answers_per_person(self):
        first=[dict(key=str(j),pid=j//2,D=j%11==0) for j in range(232)]
        view=[dict(key=o['key'],pid=o['pid'],index=i,text="同题") for i,o in enumerate(first[:48],1)]
        independent=[dict(u,quote="同",code="V") for u in view]
        self.assertEqual(len(op.align(first,independent,view)),48)
        independent[7]['pid']=0
        with self.assertRaises(AssertionError):
            op.align(first,independent,view)
        independent[7]['pid']=3
        first[1]['D']="false"
        with self.assertRaises(AssertionError):
            op.align(first,independent,view)
