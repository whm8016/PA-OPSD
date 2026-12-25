"""Prepare masked human-readable local checks. No score calls. Separate held labels."""
from . import *
from ..dk_teacher128 import header,qid
from ..dk_teacher128.compare import pair
import re,random,sys
import numpy as np

def prepare(tag,arms):
    d=R/tag
    d.mkdir()
    dev=rows(A/'first_fit01/payload/dev.jsonl')
    data={}
    for arm in arms:
        p=R/arm
        assert read(p/'verified.json')['text_sha']==sha(p/'result/responses.jsonl')
        data[arm]=rows(p/'result/responses.jsonl')
    rng=random.Random(427)
    task=[]
    order=[]
    for i,x in enumerate(dev):
        q=header(x)
        if 'image_' in q:continue
        seq=list(arms)
        rng.shuffle(seq)
        for a in seq:
            assert data[a][i]['id']==x['id']
        q=q.split('知识点:')[0].split(']\n',1)[-1].replace('$$','').strip()
        task.append(dict(i=i+1,q=q,reply=[data[a][i]['content'] for a in seq]))
        order.append(dict(i=i+1,q=qid(x),arms=seq))
    assert len(task)==86
    lines(d/'blind.jsonl',task)
    lines(d/'key.jsonl',order)
    dump(d/'locked.json',dict(n=86,blind=sha(d/'blind.jsonl'),key=sha(d/'key.jsonl'),arms=arms))
def show(tag,k,n):
    data=rows(R/tag/'blind.jsonl')
    for x in data[int(k):int(k)+int(n)]:
        print(x['i'],x['q'])
        for y in x['reply']:print(' '.join(y.split()).replace('**',''))
def report(tag,name):
    d=R/tag
    out=R/name
    out.mkdir()
    meta=read(d/'locked.json')
    assert meta['key']==sha(d/'key.jsonl') and meta['blind']==sha(d/'blind.jsonl')
    labels=[z.strip().split(maxsplit=2) for z in (d/'marks.txt').read_text('utf8').splitlines() if z.strip()]
    assert len(labels)==86
    dump(out/'lock.json',dict(input=sha(d/'marks.txt'),lock=sha(d/'locked.json')))
    keys=rows(d/'key.jsonl')
    ids=[z['q'] for z in keys]
    scores={a:[] for a in meta['arms']}
    for (i,code,reason),z in zip(labels,keys,strict=True):
        assert int(i)==z['i'] and len(code)==len(z['arms']) and set(code)<=set('RCAODPU')
        for a,c in zip(z['arms'],code):scores[a].append(c)
    agg={}
    for a,marks in scores.items():
        data=rows(R/a/'result/responses.jsonl')
        assert len(data)==140
        agg[a]=dict(text={s:marks.count(s) for s in 'RCAODPU'},error=sum(s in 'RCAO' for s in marks),progress=marks.count('P'),
            bracket=sum(bool(re.search(r'\[\d+\]',r['content'])) for r in data),n=140,blank=sum(not r['content'] for r in data))
    paired={}
    if len(scores)==2:
        a,b=meta['arms']
        for key,group in [('error','RCAO'),('progress','P')]:
            paired[key]=pair(*[np.array([c in group for c in scores[k]],float) for k in (b,a)],ids)
    res=dict(arms=agg,paired=paired,api=0)
    dump(out/'verified.json',res)
    print(res)
if __name__=='__main__':
    action,tag,*args=sys.argv[1:]
    if action=='prepare':prepare(tag,args)
    if action=='show':show(tag,*args)
    if action=='report':report(tag,*args)
