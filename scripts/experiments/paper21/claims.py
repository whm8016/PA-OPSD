"""History audit shows the public card and the response. No use of hidden reference."""
from . import P,R,read,rows,lines,dump,sha,hidden
from ..dk_teacher128 import card,header
import random,sys
def build(tag,source,arm):
    out=R/tag;out.mkdir()
    p=R/source/(arm+'.jsonl')
    assert sha(p)==read(p.parent/'verified.json')['files'][p.name]
    dev=rows(P/'dev.jsonl')
    data=rows(p);assert len(data)==140
    ii=list(range(140));random.Random(9860+int(tag[-2:])).shuffle(ii)
    lines(out/'blind.jsonl',[dict(n=j+1,now=header(dev[i]).split('时间: ')[-1].splitlines()[0],card=card(dev[i])['可引用历史'],reply=data[i]['text']) for j,i in enumerate(ii)])
    dump(out/'key.json',dict(arm=arm,source=sha(p),order=ii,blind=sha(out/'blind.jsonl')))
if __name__=='__main__':
    hidden()
    build(*sys.argv[1:])
