"""Mask arm names during review and join human-readable judgments to immutable generations."""
from .evaluate import *
from collections import defaultdict
import json

def prepare(o):
    o.mkdir()
    root=o.parent
    panel=root/'panel01'
    paired=rows(panel/'dev_pairs.jsonl')
    items=rows(panel/'dev.jsonl')
    idx=sorted({a[role] for a in paired for role in ('yes','no')})
    assert len(idx)==22
    unique={}
    linked=[]
    for model in MODELS:
        src=(root/'capture01' if model=='parent' else root/'fit01')/'result'/(model+'_dev.jsonl')
        msgs=rows(src);assert len(msgs)==len(items)
        for i in idx:
            t=items[i-1];v=msgs[i-1]
            assert t['id']==v['id'] and t['prompt']==v['prompt']
            cur=facts(t)[0]
            if cur not in ['1352','3816','441','4144']:continue
            text=v['content']
            key=hashlib.sha256((cur+'\n'+text).encode()).hexdigest()
            unique[key]=dict(key=key,q=cur,content=text)
            linked.append(dict(i=i,arm=model,key=key))
    order=sorted(unique);random.Random(1216).shuffle(order)
    for j,k in enumerate(order,1):
        add(o/'masked.jsonl',dict(j=j,**unique[k]))
    write(o/'links.json',linked)
    print(len(idx),len(linked),len(order),Counter(a['q'] for a in unique.values()))

def score(dst,marks):
    dst.mkdir()
    root=dst.parent
    prev=root/'masked01'
    items=rows(prev/'masked.jsonl')
    links=read(prev/'links.json')
    assert {v['key'] for v in items}=={v['key'] for v in links}
    annotations={}
    for line in marks.read_text('utf8').splitlines():
        if not line.strip():continue
        k,s,note=line.split(' ',2)
        assert s in ['ok','error','unclear','answer'] and note and int(k) not in annotations
        annotations[int(k)]=dict(label=s,note=note)
    assert set(annotations)==set(range(1,len(items)+1))
    by={v['key']:dict(**v,**annotations[v['j']]) for v in items}
    records={m:read(root/('eval01/'+m+'_claims.json')) for m in MODELS}
    out=defaultdict(dict)
    for a in links:
        m,i=a['arm'],a['i'];v=by[a['key']]
        good=v['label']=='ok'
        r=records[m][i-1]
        assert i==r['i']
        row=dict(**a,math=good,history=r['ok'],joint=good and r['ok'],**{k:x for k,x in v.items() if k!='key'})
        out[m][i]=row
        add(dst/'scored.jsonl',row)
    summary={}
    for m,x in out.items():
        assert set(x)==set(out['parent'])
        summary[m]=dict(n=len(x),math=sum(a['math'] for a in x.values()),joint=sum(a['joint'] for a in x.values()),
             errors=sum(a['label']=='error' for a in x.values()),
             fixed=[i for i in x if not out['parent'][i]['math'] and x[i]['math']],
             broken=[i for i in x if out['parent'][i]['math'] and not x[i]['math']])
    print(summary)
    write(dst/'summary.json',summary)
    write(dst/'hashes.json',dict(source=digest(prev/'masked.jsonl'),marks=digest(marks)))
if __name__=='__main__':
    if len(sys.argv)==2:prepare(Path(sys.argv[1]))
    else:score(Path(sys.argv[1]),Path(sys.argv[2]))
