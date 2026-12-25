"""Supplementary review of the old item itself (content and time), with judgments hidden."""
from .common import *
from .events import bank
from .binding import message_hash
from datetime import datetime as dt
from statistics import median
def create(history):
    data=rows(pin(history,'samples.jsonl'));b=bank()
    review=[]
    for t,p in zip(data,frozen(),strict=True):
        assert t['u']==p['u']
        for a in ARMS:
            z=t[a]
            for i,c in enumerate(z['claims']):
                if c['scope']!='card':continue
                q=c['q'];old=b[q];new=b[p['q']]
                latest=max(x['t'] for x in c['card'])
                lag=(dt.fromisoformat(p['t'])-dt.fromisoformat(latest)).total_seconds()
                assert lag>0
                review.append(dict(old=q,present=p['q'],old_body=old['body'],current=new['body'],
                  old_image=bool(old['image']),current_image=bool(new['image']),text=z['text'],
                  u=t['u'],claim=i,slot=z['slot'],arm=a,lag=lag,when=latest,current_time=p['t'],
                  possible='刚才' in z['text'],visible=c['visible'],hist=c['claim']))
    review.sort(key=lambda x:(int(x['old']),message_hash(x['text'])))
    return review
def hidden(r,index):
    return dict(num=index,**{k:r[k] for k in ['old','old_body','old_image','present','current','current_image','text']})
def prepare(out,history):
    data=create(history)
    assert len(data)==356
    dump(out/'samples.jsonl',[hidden(t,i) for i,t in enumerate(data)])
    write(out/'verified.json',dict(n=len(data),history=history,hash=sha(pin(history,'samples.jsonl')),file=sha(__file__),api=0))
    print('visible reference mentions',len(data))
def annotate(seq,explanations,source):
    codes=seq.split()
    assert len(codes)==len(source),(len(codes),len(source))
    reasons={int(t.split(' ',1)[0]):t.split(' ',1)[1] for t in explanations.splitlines() if t.strip()}
    result=[]
    for x,code in zip(source,codes,strict=True):
        i=x['num']
        assert re.fullmatch('[CDUW][ty]?',code),(i,code)
        if code[0]=='D':assert i in reasons,i
        if len(code)>1:assert ('刚才' if code[1]=='t' else '昨天') in x['text'],(i,code)
        result.append(dict(num=i,hash=message_hash(x),code=code[0],time=code[1:] or None,note=reasons.pop(i,None)))
    assert not reasons,reasons
    return result
def summary(g):
    intervals=[x['lag']/3600 for x in g if x['time']=='t']
    yes=[x for x in g if x['time']=='y']
    return dict(mentions=len(g),responses=len(set(x['slot'] for x in g)),old_items=len({t['old'] for t in g}),
       knowledge=Counter(x['code'] for x in g),with_image=Counter(x['code'] for x in g if x['old_image']),
       any_direct_conflict=len(set(x['slot'] for x in g if x['code']=='D')),
       time_just=len(intervals),day_or_more=sum(h>=24 for h in intervals),week_or_more=sum(h>=24*7 for h in intervals),
       month_or_more=sum(h>=24*30 for h in intervals),hours_max=max(intervals,default=None),
       hours_median=median(intervals) if intervals else None,
       yesterday=len(yes),yesterday_matches=sum((dt.fromisoformat(x['current_time']).date()-dt.fromisoformat(x['when']).date()).days==1 for x in yes))
def audit(out,blind,book):
    cfg=load(pin(blind));assert sha(__file__)==cfg['file']
    data=create(cfg['history']);z=rows(pin(blind,'samples.jsonl'));checks={}
    for path in sorted((F/book).glob('*.txt')):
        start,end=map(int,path.stem.split('_'))
        s,reasons=read(path).split('---')
        for label in annotate(s,reasons,z[start:end]):
            i=label['num'];assert i not in checks and i<len(data)
            checks[i]=label
    assert len(checks)==len(data)
    for i,(x,y) in enumerate(zip(data,z,strict=True)):
        assert hidden(x,i)==y and message_hash(y)==checks[i]['hash']
        x.update(checks[i])
    dump(out/'samples.jsonl',data)
    refs=defaultdict(list);people=frozen()
    for t in people:
        for a in ALL:refs[a].extend(x for x in data if x['arm']==assign(t,a) and x['u']==t['u'])
    r={a:summary(g) for a,g in refs.items()};r['all']=summary(data)
    write(out/'groups.json',r)
    write(out/'verified.json',dict(input=cfg,api=0,n=len(checks),hashes={t.name:sha(t) for t in (F/book).glob('*.txt')}))
    print('all',r['all'])
def run(out,mode,*params):{'prepare':prepare,'audit':audit}[mode](out,*params)
