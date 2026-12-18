"""Enumerate raw uses of ambiguous, absent and only-wrong identifiers in full replies."""
from .compare import *
from ..math_weight.chronology import data,src,packet
from ...tutor_repair.task import REF
from collections import Counter
from random import Random

def run(out,folder):
    out.mkdir();data.verify(src)
    srcfile=BASE/folder/'paired.jsonl'
    assert sha(srcfile)==load(BASE/folder/'verified.json')['hashes']['paired.jsonl']
    items=[];index=[]
    for x,t,p in zip(read(BASE/'full_panel01/dev.jsonl'),read(srcfile),read(src/data.DEV_PROMPTS),strict=True):
        assert x['id']==p['sample_id']==t['id']
        cur,hist=packet.tb.cc.unpack(dict(sample_id=t['id'],messages=p['messages'][:2]))
        cid,good,bad=facts(x)
        assert q(cur)==cid
        seen={}
        for a in ARMS:
            y=t[a]
            for i,num in enumerate(dict.fromkeys(y['refs'])):
                if num in good:continue
                occurrences=[z for z in hist if q(z)==num and date(z)<date(cur)]
                matched=[z for z in split(x)[1][H] if q(z)==num]
                flag='wrong' if num in bad else 'conflict' if matched else 'outside'
                key=(num,y['text'])
                if key not in seen:
                    seen[key]=len(items)
                    cites=[(m.start(),m.end()) for m in REF.finditer(y['text']) if m[1]==num]
                    assert cites
                    items.append(dict(number=t['number'],q=cid,num=num,flag=flag,first=i==0,reply=y['text'],card=matched,
                        history=occurrences,earlier=len(occurrences),any_correct=any(h.endswith('结果: 正确') for h in occurrences),
                        preview=' … '.join(y['text'][max(0,k-23):l+53] for k,l in cites)))
                index.append(dict(number=t['number'],arm=a,key=seen[key],flag=flag))
    order=list(range(len(items)));Random(1216).shuffle(order)
    write(out/'cases.jsonl',[dict(item=j+1,**items[i]) for j,i in enumerate(order)])
    write(out/'mapping.jsonl',[dict(item=order.index(a['key'])+1,**a) for a in index])
    print(len(items),len(index))
    save(out/'done.json',dict(source=sha(srcfile),api=0,entry=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
