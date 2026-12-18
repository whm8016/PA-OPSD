"""A necessary-condition sensitivity check, separate from all DK and official scores."""
from .assess import *
from ..tutor_repair.task import REF as ids
def status(t,text):
    _,positive,negative=facts(t)
    for sent in re.split('[。？！；\\n]',text):
        ref=set(ids.findall(sent))
        right=bool(re.search('做对|答对|回答正确|作答正确|做正确',sent))
        wrong=bool(re.search('做错|答错|回答错误|作答错误|没做对|没答对',sent))
        if right!=wrong and ref&(positive if right else negative):
            return True
    return False
def review(o,*sources):
    b=o.parent;o.mkdir();result={}
    for src,people in zip(sources[::2],sources[1::2],strict=True):
        panel={t['i']:t for t in rows(b/people)}
        out=defaultdict(Counter)
        for x in rows(b/src/'items.jsonl'):
            t=panel[x['i']];yes=status(t,x['text'])
            z=out[x['name']];z.update(dict(n=1,dk=x['ok'],explicit=yes,both=x['ok'] and yes,missed=x['ok'] and not yes))
            add(o/'items.jsonl',dict(src=src,name=x['name'],i=x['i'],j=x['j'],dk=x['ok'],explicit=yes,text=x['text']))
        result[src]=dict(out)
        print(src,[(k,t['n'],t['dk'],t['both']) for k,t in out.items()])
    write(o/'report.json',result)
if __name__=='__main__':
    from collections import defaultdict
    review(Path(sys.argv[1]),*sys.argv[2:])
