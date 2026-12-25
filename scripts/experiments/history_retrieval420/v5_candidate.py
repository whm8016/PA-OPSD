"""Opt-in v5. Same projector over frozen out-of-fold cards and the live V4 entry.
Only public events enter the transform. No special treatment of student/question IDs.
"""
import argparse,hashlib,json
from pathlib import Path
from . import v5_recall as rec, v5_rerank as order, v5_visibility as vis
from .teaching import Harness as V4,validate,audit,sha

MODES=('v4','recall','veto','candidate')
def identity(base,mode,view):
    if mode not in MODES or view not in vis.ARMS:raise ValueError('Unknown variant')
    if mode=='v4' and view=='full':return base
    spec=dict(base=base,mode=mode,view=view,files={p.name:sha(p) for p in [
        Path(__file__),Path(rec.__file__),Path(order.__file__),Path(vis.__file__),Path(rec.stem.__code__.co_filename)]})
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()

def prefer(now,old,items):
    if not items or len(old)>=6:return None
    chosen=items[0]
    # Empty cards can use a definite match. Otherwise promote only a distinctive
    # operation absent from existing evidence, and keep every V4 event visible.
    if not old:return chosen
    kind=chosen['reason']
    if kind not in ('多边形内角和','单未知数等式'):return None
    if any(kind==rec._signature(rec.stem(t)) for t in old):return None
    if kind=='单未知数等式' and not all('解方程' in t for t in (now,chosen['event'])):return None
    return chosen

def transform(row,base,mode='candidate',view='full'):
    """Internal transform of a trusted, frozen V4 record matched to its original prefix."""
    clean=validate(row)
    now,h=clean['question_info'],clean['history_info']
    if base['id']!=clean['sample_id'] or 'response' in base:raise ValueError('Expected aligned, unscored input')
    x=vis.project(base,'full')
    head,c,tail=vis.parse(x['public'])
    old=c[vis.HIST]
    if head.strip()!='当前题\n'+now or old!=[h[k-1] for k in x['positions']]:
        raise ValueError('Wrong event prefix')
    proto=identity(x['protocol'],mode,view)
    reason='unchanged'
    if mode in ('recall','candidate'):
        items=[dict(**t,event=h[t['pos']-1]) for t in rec.cross_candidates(now,h)]
        item=prefer(now,old,items)
        if item:
            pos=item['pos']
            if pos in x['positions'] or vis.qid(now)==item['q']:raise ValueError('Repeated event')
            reason='cross_'+item['reason']
            # Preserve the original first choice. Include the new event as a
            # second primary unless the card is empty. Never evict a demonstration.
            insert=int(bool(x['main']))
            x['positions'].insert(insert,pos)
            x['main']=x['positions'][:min(len(x['main'])+1,2)]
            x['support']=x['positions'][len(x['main']):]
            c[vis.MAIN]=len(x['main'])
            c[vis.POS]=x['positions']
            c[vis.HIST].insert(insert,item['event'])
            c[vis.REL].insert(insert,'跨标签题面关系')
            c[vis.HINT]=(c[vis.HINT][:insert]+['可核对'+item['reason']])[:len(x['main'])]
            c[vis.TIED]=[p for p in x['positions'] if order.time_of(h[p-1])==order.time_of(now)]
    if mode in ('veto','candidate') and reason=='unchanged':
        d=order.decide(now,h,x['ranking'],x['main'],x['support'],mode='veto_only')
        if d['reason']=='skip_all_conflicts':
            x.update(main=[],support=[],positions=[])
            for k in (vis.HIST,vis.POS,vis.REL,vis.TIED,vis.HINT):c[k]=[]
            c[vis.MAIN]=0;reason=d['reason']
    if reason!='unchanged':
        x['public'][1]['content']=head+vis.MARK+json.dumps(c,ensure_ascii=False)+'\n'+tail
    z=vis.project(x,view)
    if proto!=base['protocol']:
        z['v4_ranking']=z.pop('ranking')
        z.update(source_protocol=base['protocol'],protocol=proto,mode=mode,view=view,decision=reason)
    return z

class Harness:
    """New students use the frozen V4 bundle. Applications send only public to the writer."""
    def __init__(self,bundle,mode='candidate',view='full'):
        self.v4=V4(bundle);self.mode=mode;self.view=view
        self.protocol=identity(self.v4.protocol,mode,view)
    def predict(self,row):
        return transform(row,self.v4.predict(row),self.mode,self.view)
    def check(self,row,record,reply):
        expected=self.predict(row)
        for k in ('id','protocol','public','positions','prediction'):
            if expected[k]!=record[k]:raise ValueError('Response input mismatch '+k)
        return audit(expected,validate(row),reply)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('bundle','input','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--mode',choices=MODES,default='candidate')
    p.add_argument('--view',choices=vis.ARMS,default='full')
    a=p.parse_args();entry=Harness(a.bundle,a.mode,a.view)
    with a.input.open(encoding='utf8') as f,a.output.open('x',encoding='utf8') as dst:
        for line in f:
            print(json.dumps(entry.predict(json.loads(line)),ensure_ascii=False),file=dst)
