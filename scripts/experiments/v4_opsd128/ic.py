"""Use the established single-response IC judge for the prespecified S/E pair only."""
from ..instructional_correctness import ic_pair as ic, ic_pair_report as report
from ..instructional_correctness.prepare import messages,digest
from ..sft_foundation23.common import *
from ..sft_foundation23.analysis import get_paths
from ..dk_teacher128.grade import budget
from .score import verify_source, CAP
import random,sys,os,ctypes,csv
from collections import Counter
from statistics import mean
import numpy as np
PREVIOUS=B/'ic_pair_20261223_r1'
LIMIT=180
def panel(root,arms,ejob):
    historical,old_cost=report.read_scores(PREVIOUS)
    old=read(PREVIOUS/'prep01/config.json')
    assert old['endpoint']==ic.URL and old['model']==ic.MODEL and old['temperature']==0 and old['thinking']=='disabled'
    assert sha(ic.SRC/'jobs.jsonl')==read(ic.SRC/'status.json')['jobs']
    prior=rows(ic.SRC/'jobs.jsonl')
    frozen=rows(ic.SRC/'panel.jsonl')
    dev=rows(V/'pack01/v4/dev.jsonl')
    norm=lambda s:' '.join(s.split())
    bank=gold()
    alljobs={};groups=[];locs={};cache={}
    for arm in arms:
        src=get_paths('v4_public')[1] if arm=='S' else verify_source(root,arm,ejob)
        locs[str(src)]=sha(src)
        for i,(row,x,y,h) in enumerate(zip(rows(src),dev,prior,frozen,strict=True),1):
            assert x['id']==row['id']==h['id'] and row['prompt']==prompt(x['public'])
            cur,tail=x['public'][1]['content'].split('学情记录\n')
            data=dict(y['data'],MODEL=row['content'])
            assert data['QUESTION']==cur.split('知识点:')[0].strip()
            assert data['HISTORY']==json.loads(tail.splitlines()[0])['可引用历史']
            assert norm(data['GOLD'])==norm(bank[x['id']]['content'])
            assert y['uid']==h['uid']==digest(messages(y['data']))
            msg=messages(data)
            uid=digest(msg)
            groups.append(dict(arm=arm,i=i,id=x['id'],qid=cur.splitlines()[1],uid=uid,history=len(data['HISTORY']),reused=uid in historical))
            if uid in historical:
                cache[uid]=historical[uid]
            else:alljobs[uid]=dict(uid=uid,task='old',messages=msg,size=len(data['HISTORY']))
    assert len(groups)==140*len(arms) and len(alljobs)<=146
    assert sum(t['reused'] for t in groups if t['arm']=='S')==134
    return groups,list(alljobs.values()),locs,cache

def prepare(out,arms,ejob):
    root=out.parent.parent
    assert arms in ['S','SE']
    groups,jobs,locs,cache=panel(root,arms,ejob)
    random.Random(42).shuffle(jobs)
    save(out/'panel.jsonl',groups);save(out/'jobs.jsonl',jobs);dump(out/'cache.json',cache)
    locs.update({str(p):sha(p) for p in [out/'panel.jsonl',out/'jobs.jsonl',out/'cache.json',Path(ic.__file__),Path(ic.judge.__file__),Path(__file__)]})
    cfg=dict(arms=arms,model=ic.MODEL,endpoint=ic.URL,cap=LIMIT,code=sha(Path(ic.__file__)),n=len(jobs),seed=42,
             temperature=0,max_tokens=12288,thinking='disabled',files=locs,content_cap=CAP,previous=PREVIOUS.as_posix(),calls_added=0)
    dump(out/'config.json',cfg)
    print(dict(arms=arms,all=len(groups),reused=len(cache),new=len(jobs),api=0))
def call(out):
    root=out.parent.parent
    fr=out.parent/'prep01'
    cfg=read(fr/'config.json')
    assert cfg['arms']=='SE' and cfg['cap']==LIMIT and cfg['content_cap']==CAP
    assert CAP+LIMIT<=1000 and budget(root/'content01/calls')[0]<=CAP
    assert os.environ.get('OPSD_EVAL_PROVIDER','bupt')=='bupt' and not ctypes.windll.kernel32.GetConsoleWindow()
    assert all(read(root/('grade01_'+k)/(k+'.verified.json'))['n']==140 for k in 'AE')
    assert read(root/'grade01/config.json')['api_max_ic']==LIMIT
    assert not list(root.glob('ic*/call*/*.claim')) or all(x.parent.parent==out.parent for x in root.glob('ic*/call*/*.claim'))
    ic.LIMIT=LIMIT
    ic.run(out,fr,LIMIT)
def summarize(out):
    root=out.parent
    g=rows(root/'prep01/panel.jsonl')
    fresh,stats=report.read_scores(root)
    assert stats['cost']['calls']<=LIMIT
    old=read(root/'prep01/cache.json')
    assert not set(fresh)&set(old)
    valid={**old,**fresh}
    arr={};groups={}
    details=[]
    for arm in 'SE':
        rows_arm=[x for x in g if x['arm']==arm]
        assert len(rows_arm)==140 and [x['i'] for x in rows_arm]==list(range(1,141))
        items=[valid.get(x['uid'],dict(status='missing',correctness_score=None,reason='')) for x in rows_arm]
        for row,y in zip(rows_arm,items):details.append(dict(**row,**y))
        scores=[y['correctness_score'] for y in items if y['status']=='scored']
        extra=140-len(scores)
        groups[arm]=dict(n=140,scored=len(scores),status=Counter(z['status'] for z in items),
                         mean=mean(scores) if scores else None,risks=sum(x<=3 for x in scores),
                         bounds=[(sum(scores)+extra)/140,(sum(scores)+5*extra)/140])
        arr[arm]=np.array([x['correctness_score'] for x in items],dtype=float)
    q=np.asarray([x['qid'] for x in g if x['arm']=='S'])
    mask=np.isfinite(arr['E']) & np.isfinite(arr['S'])
    a=(arr['E']-arr['S'])[mask]
    _,idx=np.unique(q[mask],return_inverse=True);n=int(idx.max())+1
    weights=np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=20000)
    delta=(weights@np.bincount(idx,weights=a))/(weights@np.bincount(idx))
    pair=dict(n=int(mask.sum()),question_clusters=n,mean=float(a.mean()),ci=np.quantile(delta,[.025,.975]).tolist(),
              wins=int((a>0).sum()),ties=int((a==0).sum()),losses=int((a<0).sum()))
    save(out/'details.jsonl',details)
    result=dict(groups=groups,pair=pair,usage=stats,reused=len(old),total=len(details),hash=sha(out/'details.jsonl'),api_added=0)
    dump(out/'verified.json',result);print(result)
if __name__=='__main__':
    out=Path(sys.argv[1])
    op=sys.argv[2]
    if op=='prepare':prepare(out,*sys.argv[3:])
    elif op=='call':call(out)
    elif op=='report':summarize(out)
    else:raise ValueError(op)
