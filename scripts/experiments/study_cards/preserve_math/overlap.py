"""Additional text-level sensitivity check. Never modifies the frozen panel."""
from .panel import *
from difflib import SequenceMatcher
import re
def stem(s):
    return re.sub(r'[^0-9\u4e00-\u9fff]','',s.split('知识点')[0].split(']',1)[1].split('A:')[0])
def run(out):
    out.mkdir()
    p=BASE/'panel01'
    m=read(p/'manifest.json')
    for k,v in m['files'].items():assert digest(p/k)==v
    t=rows(p/'repair.jsonl')+rows(p/'keep.jsonl')
    current=[split(x)[0] for x in t]
    hist=[y for x in t for y in split(x)[1][H]]
    def nearest(txt,pool):
        s=stem(txt)
        sc,b=max((SequenceMatcher(None,s,stem(v),autojunk=False).ratio(),v) for v in pool if 'image_' not in v)
        return dict(score=sc,match=q(b),text=b.split('知识点')[0])
    a=[];b=[];c=[]
    for i,x in enumerate(rows(p/'dev.jsonl'),1):
        cur=split(x)[0]
        if x['q'] in {q(y) for y in hist}:a.append(i)
        if 'image_' in cur:continue
        d=nearest(cur,current);h=nearest(cur,hist)
        if d['score']>=.85:b.append(i)
        if h['score']>=.85:c.append(i)
        add(out/'nearest.jsonl',dict(number=i,q=x['q'],current=cur.split('知识点')[0],train=d,history=h))
    print('qid_history',a,'similar_current',b,'similar_history',c)
    write(out/'done.json',dict(code=digest(__file__),input=digest(p/'manifest.json'),api=0,
          hist=a,current=b,close_history=c,hashes={'nearest.jsonl':digest(out/'nearest.jsonl')}))
if __name__=='__main__':run(BASE/sys.argv[1])
