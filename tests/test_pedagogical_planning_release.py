"""CPU tests. Do not read sealed examples, call a judge or open a GPU connection."""
import unittest
from scripts.experiments.pedagogical_planning.release_binding import Binder,STATIC,CHANNEL,LABEL
from scripts.experiments.pedagogical_planning import structure as S, structure_report as R
from scripts.experiments.pedagogical_planning.spoken import achieved
from scripts.experiments.pedagogical_planning.turns import changed
from scripts.experiments.pedagogical_planning.common import NEW,pin,load,rows,sha

class FakeStore:
    def __init__(self,correct=0):
        self.value=correct
        self.t='2021-01-02T03:04:05.050010'
        self.event_time='2021-01-02T03:04:05.050009'
        self.mixed=False
    def get_state(self,sid,q,t,task,version):
        if task!='current_error' or version!=LABEL or t!=self.t:raise ValueError()
        channel=dict(support_i=[11] if self.value else [],counter_i=[] if self.value else [11],n_batches=1,n_events=1)
        return dict(version=LABEL,item_version=STATIC,cutoff=t,channels={CHANNEL:channel},
                    opposing_retries=([{'question_id':'1118'}] if self.mixed else []))
    def get_item(self,q):
        return dict(version=STATIC,cluster=q,math=dict(op='F',condition='直接|标准',goal_key='除数'))
    def resolve(self,sid,q,t,i,c):
        if i!=11 or c!=CHANNEL:raise ValueError()
        return dict(first=True,i=11,pos=1,q='1118',t=self.event_time,correct=self.value)

class TestRelease(unittest.TestCase):
    def test_explicit_schema_and_cross_version(self):
        class Stale(FakeStore):
            def get_state(self,*args,**kw):
                return dict(super().get_state(*args,**kw),version='obsolete')
        s=Stale()
        self.assertRaises(ValueError,Binder(s).offer,'user','2287',s.t)
        self.assertRaises(ValueError,Binder,s,version='unrecognized')
        self.assertRaises(ValueError,Binder(s,version='lt-state-20261218.2').offer,'user','2287',s.t)

    def test_recall_error(self):
        s=FakeStore();b=Binder(s);k=('user','2287',s.t,'own')
        a=b.offer(*k)
        self.assertNotIn('1118',str(a.visible()))
        self.assertNotIn('user',str(a.visible()))
        self.assertEqual(b.bind(*k,a.tag,'HCKPF')['status'],'conflict')
        f=b.bind(*k,a.tag,'HCKRF')
        self.assertIn('050009',f['fact'])
        self.assertIn('答错了',f['fact'])
        self.assertEqual(f['i'],11)
        self.assertEqual(b.bind(*k,a.tag,'AOXNW')['status'],'declined')
        self.assertEqual(b.bind(*k,a.tag,'AOXNW ' )['status'],'invalid')
        self.assertRaises(ValueError,b.bind,'other','2287',s.t,'own',a.tag,'HCKRF')
    def test_time_and_mixed(self):
        s=FakeStore(1);b=Binder(s);s.event_time=s.t
        self.assertRaises(ValueError,b.offer,'user','2287',s.t)
        s=FakeStore(1);s.mixed=True
        self.assertFalse(Binder(s).offer('user','2287',s.t).cards)
    def test_remap(self):
        s=FakeStore(1);b=Binder(s);k=('user','2287',s.t)
        for arm,code in [('own','K'),('alias','J'),('reverse','K')]:
            a=b.offer(*k,arm)
            self.assertEqual(b.bind(*k,arm,a.tag,'HO'+code+'PS')['i'],11)
        a=b.offer(*k,'none')
        self.assertEqual(b.bind(*k,'none',a.tag,'HOKPS')['status'],'unavailable')
        self.assertIsNone(a.visible()['support_batches'])
    def test_arithmetic(self):
        self.assertEqual(S.arithmetic('2*20+10',{}),50)
        self.assertEqual(S.arithmetic('b-6',dict(b=12)),6)
        self.assertRaises(ValueError,S.arithmetic,'b.__class__',{})
        self.assertRaises(ValueError,S.arithmetic,'sum([1])',{})
    def test_paired_inference(self):
        def x(j):return {a:{c:{'ok':int(a=='x' and c=='A' and j)} for c in 'AH'} for a in 'xy'}
        m=R.difference([x(True),x(True),x(False)],'ok','x','y','AH')
        self.assertEqual(m['net'],2)
        self.assertEqual(m['rate'],1/3)
        self.assertEqual(m['flip_two_sided'],.5)
        self.assertEqual(m['tie'],1)
    def test_undefined_is_not_clarification(self):
        t=dict(plan='UCXNF',label=dict(clarify=False,action='N'))
        self.assertFalse(achieved(t));t['label']['clarify']=True
        self.assertTrue(achieved(t))
    def test_precision(self):
        self.assertTrue(changed([0.,0.125],[0.25,0.])['flip'])
        self.assertTrue(changed([0.,.25],[0.,.25])['near'])
        self.assertRaises(AssertionError,changed,[.1,.2],[5.,.2])
    def test_packaged_train_side(self):
        root=NEW/'handoff01'
        if not root.exists():return
        dest=root/'delivery';meta=load(pin(root.name,root=NEW))
        self.assertEqual(sha(dest/'manifest.json'),meta['manifest'])
        manifest=load(dest/'manifest.json')
        self.assertEqual(set(manifest['files']),{p.name for p in dest.iterdir()}-{'manifest.json'})
        for f,h in manifest['files'].items():self.assertEqual(sha(dest/f),h)
        for t in rows(dest/'inputs.jsonl'):
            self.assertEqual(t['split'],'train')
            self.assertEqual(set(t),{'id','split','messages','input_ids','options','letters'})
        self.assertEqual(meta['dev_exported'],0)
if __name__=='__main__':unittest.main()
