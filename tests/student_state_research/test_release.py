"""Run with the path to the self-contained release directory. Requires only the standard library."""
import json,sys,unittest,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
directory=ROOT/'outputs/pa_opsd/student_state_research/20261218_r1/handoff03/release'
if __name__=='__main__' and len(sys.argv)>1 and (Path(sys.argv[1])/'lookup.py').is_file():
    directory=Path(sys.argv.pop(1))
if not (directory/'lookup.py').is_file() and __name__!='__main__':
    raise unittest.SkipTest("Requires the private LongTutor release bundle")
spec=importlib.util.spec_from_file_location('release_api',directory/'lookup.py')
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=api.Store(directory)
        cls.args=list(next(iter(cls.store.index))[:3])
    def synth(self,sid,q,t,h):
        return api.build_state(sid,q,t,h,self.store.items)
    def test_no_silent_repair(self):
        sid,q,t=self.args
        for args in [(sid,'99999',t),('other',q,t),(sid,q,t[:10]),(sid,q,t+'Z'),(sid,q,'2001-01-01T00:00:00'),
                    (sid,q,t,'other'),(sid,q,t,api.TASK,'old')]:
            with self.assertRaises(api.StateError):self.store.get_state(*args)
    def test_fraction(self):
        k=next(z for z in self.store.index if '.' in z[2])
        self.assertEqual(k[2],self.store.get_state(*k)['cutoff'])
        with self.assertRaises(api.StateError):self.store.get_state(k[0],k[1],k[2][:19])
        event=dict(sample_id=k[0],i=0,pos=1,q=k[1],correct=0,t=k[2][:19])
        self.assertEqual(1,self.synth(*k[:3],[event])['prefix_size'])
    def test_ties_and_retries(self):
        a=('s','1035','2021-05-01T00:00:00')
        def rec(n,d,q,y):
            return dict(sample_id='s',t=d+'T00:00:00',q=q,i=n,pos=n+1,correct=y)
        history=[rec(0,'2021-04-10','1140',0),rec(1,'2021-04-10','1142',1),
                 rec(2,'2021-04-11','1140',1),rec(3,'2021-05-01','245',0),rec(4,'2021-05-03','1142',0)]
        v=self.synth(*a,history)
        self.assertEqual(v,self.synth(*a,history[:3]))
        self.assertEqual(v['opposing_retries'][0]['events'],[0,2])
        self.assertEqual(v['channels']['operation']['support_i'],[1])
        self.assertEqual(v['channels']['same_condition_role']['counter_i'],[0])
        self.assertEqual(v['channels']['overall']['batch_correct_rate'],.5)
        self.assertIsNone(v['channels']['overall']['uncertainty']['range'])
        self.assertIsNone(v['unsupported']['individual_cause'])
        for bad in [[history[1]],[history[0],history[0]],[dict(history[0],sample_id='t')],[dict(history[0],correct=2)]]:
            with self.assertRaises(api.StateError):self.synth(*a,bad)
    def test_id_and_content(self):
        x=self.store.get_state(*self.args)
        self.assertGreater(x['prefix_size'],0)
        z=x['evidence'][0]
        self.assertEqual(z,self.store.resolve(*self.args,z['i'],'overall'))
        with self.assertRaises(api.StateError):self.store.resolve(*self.args,-1)
        with self.assertRaises(api.StateError):self.store.resolve(*self.args,z['i'],'invalid')
    def test_no_last_item_assumption(self):
        self.assertEqual(len(self.store.items),7652)
        self.assertEqual(len({z for v in self.store.items.values() for z in v['paths']}),1235)
        self.assertNotEqual(self.store.get_item('1122')['math']['condition'],self.store.get_item(2291)['math']['condition'])
        for q in [1496,4381]:self.assertIsNone(self.store.get_item(q)['math'])
        self.assertTrue(all(v['paths'] for v in self.store.items.values()))
    def test_frozen_prefix(self):
        x=self.store.get_state(*self.args)
        h=[dict(e,sample_id=self.args[0]) for e in x['evidence']]
        self.assertEqual(x,self.store.replay(*self.args,h))
        for bad in (h[:-1],h[:-1]+[dict(h[-1],i=999999)],h[:-1]+[dict(h[-1],correct=1-h[-1]['correct'])]):
            with self.assertRaises(api.StateError):self.store.replay(*self.args,bad)
    def test_sanitized(self):
        k=self.args
        z=self.store.facts(*k)
        self.assertEqual(set(z),{'overall','recent3'})
        self.assertEqual(z['overall']['n_events'],self.store.get_state(*k)['channels']['overall']['n_events'])
        for text in ('sample_id','first_time','last_time','support_i','counter_i','question_id','teacher','probability','diagnosis'):
            self.assertNotIn(text,json.dumps(z))
        for bad in ([],['unknown'],['overall','overall'],'overall'):
            with self.assertRaises(api.StateError):self.store.facts(*k,bad)
    def test_same_time_future_not_read(self):
        a=('s','1035','2021-04-10T10:09:08')
        z=self.synth(*a,[{'sample_id':'s','t':a[2]},{'sample_id':'s','t':'2022-05-01T00:00:00'}])
        self.assertEqual(z['prefix_size'],0)
        self.assertIsNone(z['channels']['overall']['event_correct_rate'])
        self.assertEqual(z['channels']['overall']['missing_reason'],'no_earlier_batch')
if __name__=='__main__':unittest.main(verbosity=2)
