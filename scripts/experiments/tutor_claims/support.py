"""Post-hoc review of exactly the four training students with explicit joint errors."""
import sys,re
from pathlib import Path
from ..tutor_repair.task import rows,read,write,add,digest
def run(o,out):
    out.mkdir()
    pairs=rows(o/'pairs02/pairs.jsonl')
    reviewed={1,8,9,20,37,41,46,59,69,72,75}
    assert {j+1 for j,b in enumerate(pairs) if b['mixed'] and '做对' in b['excerpt']}==reviewed
    index={}
    for j in sorted(reviewed):
        b=pairs[j-1]
        ids=sorted(re.match(r'\[(\d+)\]',r)[1] for r in b['old'])
        key=b['id']
        assert index.setdefault(key,ids)==ids
    count=0
    existing={x['body'] for i,x in enumerate(pairs,1) if i in reviewed}
    for f,sha in read(o/'pairs02/summary.json')['files'].items():
        path=o.parent/f
        assert digest(path)==sha
        for x in rows(path):
            if x['id'] not in index:continue
            old=index[x['id']]
            both=all('['+n+']' in x['response'] for n in old)
            if both:
                count+=1
                assert x['response'].removesuffix('<|im_end|>') in existing
            add(out/'alternatives.jsonl',dict(id=x['id'],source=f,pair=old,both=both,text=x['response']))
    result=dict(rows=len(pairs),mixed=sum(x['mixed'] for x in pairs),explicit=sorted(reviewed),n=len(index),
                candidates=len(rows(out/'alternatives.jsonl')),mentions_both=count,different_with_both=0)
    write(out/'summary.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
