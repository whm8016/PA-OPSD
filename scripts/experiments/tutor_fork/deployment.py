"""Blind deployment readout. No logit hints, annotations, or edits are sent to the actor."""
import random
from .bank import *
from ..tutor_branch.source import key
ARMS=('parent','pair','token','equation','legacy')
def collect(o,stage):
    o.mkdir();b=o.parent
    assert read(b/('audit_'+stage)/'passed.json')['n']==88
    assert read(b/'audit_probe01/passed.json')['crossed']
    panel=b/(stage+'_in')
    ts=rows(panel/'train.jsonl')+rows(panel/'extra.jsonl')
    for v in ts:add(o/'people.jsonl',v)
    c=read(panel/'choice.json')
    links=[];pool={}
    for tag in ARMS:
        root=b/('probe01' if tag=='parent' else stage)/'result'
        files=['omit149','initial_extra'] if tag=='parent' else [tag,tag+'_extra']
        seq=[]
        for file in files:
            f=root/(file+'.jsonl')
            assert digest(f)==read(root/'done.json')['hashes'][f.name]
            seq+=rows(f)
        for k,(t,r) in enumerate(zip(ts,seq,strict=True)):
            assert all(t[f]==r[f] for f in ['prompt','prediction','id'])
            i=t['i'];v=r['content'];h=key(i,v)
            pool[h]=dict(key=h,i=i,text=v)
            z=r['tokens'];a=commonprefix([z,c['prefix']]) if i==263 else []
            reach=len(a)==len(c['prefix'])
            links.append(dict(key=h,i=i,tag=tag,q=facts(t)[0],group='target' if i==263 else 'same' if i==259 else 'other' if k<16 else 'extra',first=bool(truth(t,v)),limit=len(z)==192,common=len(a),reached=reach,chosen=z[len(a)] if reach and len(a)<len(z) else None))
    uniq=list(pool.values());random.Random(121725).shuffle(uniq);uniq.sort(key=lambda x:x['i'])
    for j,r in enumerate(uniq,1):
        r['j']=j;add(o/'blind.jsonl',r)
    for r in links:add(o/'links.jsonl',dict(r,j=pool[r['key']]['j']))
    assert len(links)==110
    write(o/'receipt.json',dict(n=len(links),unique=len(uniq),stage=stage,hashes={f.name:digest(f) for f in o.glob('*.jsonl')}))
    print(len(links),len(uniq))
def score(o,folder):
    o.mkdir();b=o.parent;d=b/folder
    for f,h in read(d/'receipt.json')['hashes'].items():assert digest(d/f)==h
    txt={str(t['j']):t for t in rows(d/'blind.jsonl')}
    marks=read(b/'direct_marks.json')
    assert set(marks)==set(txt)
    a=[]
    for v in rows(d/'links.jsonl'):
        t=txt[str(v['j'])];code,note=marks[str(v['j'])]
        assert t['i']==v['i'] and t['key']==v['key'] and note and code in ['ok','M','A','AM','unclear']
        z=dict(v,text=t['text'],code=code,note=note,ok=code=='ok' and v['first'])
        add(o/'items.jsonl',z);a.append(z)
    parent={v['i']:v for v in a if v['tag']=='parent'};assert len(parent)==22
    result={}
    for tag in ARMS:
        rs=[x for x in a if x['tag']==tag]
        assert len(rs)==len({x['i'] for x in rs})==22
        w=next(x for x in rs if x['i']==263)
        v=dict(passed={g:sum(x['ok'] for x in rs if x['group']==g) for g in ['target','same','extra','other']},
          first=sum(x['first'] for x in rs),n=len(rs),ok=sum(x['ok'] for x in rs),unclear=sum(x['code']=='unclear' for x in rs),
          changed=[x['i'] for x in rs if x['key']!=parent[x['i']]['key']],
          gain=[x['i'] for x in rs if x['ok'] and not parent[x['i']]['ok']],loss=[x['i'] for x in rs if not x['ok'] and parent[x['i']]['ok']],
          limit=[x['i'] for x in rs if x['limit']],target=w)
        result[tag]=v
        print(tag,v['passed'],v['gain'],v['loss'],w['chosen'],w['common'])
    write(o/'summary.json',dict(arms=result,marks=digest(b/'direct_marks.json'),code=digest(__file__),api=0))
if __name__=='__main__':
    {'blind':collect,'score':score}[sys.argv[2]](Path(sys.argv[1]),sys.argv[3])
