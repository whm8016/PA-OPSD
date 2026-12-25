"""Point to possible disagreements on the same current item without reading method names."""
import sys,re
from collections import defaultdict,Counter
from . import R,dump,lines,sha
from .rating import material,parse,mark,normalize
from .figures import parse as parse_picture

def gather(tag,complete=False):
    folder,blind=material(tag)
    base=parse(folder,blind,complete)
    fig=parse_picture(folder,blind,complete)
    index=defaultdict(list);freq=Counter()
    for i,(labels,note) in sorted(base.items()):
        x=blind[i-1]
        for h,(a,value) in enumerate(zip(x['answers'],labels,strict=True)):
            code,kind=mark(value)
            if x['image']:
                clue=fig[i][h]
                assert note==clue['note']
                primary=(clue['math'],clue['type'],clue['unseen'])
            else:
                primary=(code[0],kind,0)
            assert not (primary[0]=='W' and 'D' in code),(i,h)
            key=(x['q'],re.sub(r'\s+','',normalize(a)))
            index[key].append(dict(i=i,choice=chr(h+97),state=primary+('D' in code,),flags=code[1:]))
            freq[primary[0]]+=1
    issues=[];repeats=0
    for key,data in index.items():
        if len(data)<2:continue
        repeats+=1
        if len({x['state'] for x in data})>1:issues.append(dict(item=key[0],reply=key[1],values=data))
    return dict(learners=len(base),unique_within_person=sum(freq.values()),repeated_groups=repeats,
        mismatches=len(issues),state_counts=dict(freq)),issues

def check(tag,dest=None):
    meta,issues=gather(tag,bool(dest))
    print(meta)
    if not dest:
        for x in issues:print(x)
        return
    d=R/dest;d.mkdir()
    lines(d/'check.jsonl',issues)
    dump(d/'verified.json',dict(**meta,blind=sha(R/tag/'binding.json'),files={p.name:sha(p) for p in (R/tag).glob('*.tsv')},
        code=sha(__file__),details=sha(d/'check.jsonl'),api=0))
if __name__=='__main__':check(*sys.argv[1:])
