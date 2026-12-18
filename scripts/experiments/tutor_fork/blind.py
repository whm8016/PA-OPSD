from .bank import *
from ..tutor_branch.source import key,HIST
import random
def run(o):
    o.mkdir()
    pop={v['id']:v for v in rows(B/'source01/people.jsonl')}
    train=rows(C/'cycle01_in/train.jsonl')
    pool={t['id'] for t in rows(C/'screen01/feedback.jsonl')}&pop.keys()
    assert len(pool)==33
    known={v['key']:[v['code'],v['note']] for v in rows(B/'paths01/labeled.jsonl')}
    for h in rows(B/'impact02/labeled.jsonl'):
        if h['key'] not in known:known[h['key']]=[h['code'],h['note']]
    fresh={};z=[]
    for j in range(1,4):
        f=C/f'cycle0{j}/result/live_train.jsonl'
        assert digest(f)==read(f.parent/'done.json')['hashes'][f.name]
        for t,x in zip(train,rows(f),strict=True):
            if t['id'] not in pool:continue
            assert all(t[k]==x[k]==pop[t['id']][k] for k in ['id','prompt','prediction'])
            a=key(t['i'],x['content'])
            row=dict(i=t['i'],key=a,text=x['content'],tokens=x['tokens'],arm='cycle0'+str(j),first=truth(t,x['content']))
            if a not in known:fresh[a]=dict(i=t['i'],text=x['content'],key=a)
            z.append(row);add(o/'raw.jsonl',row)
    assert len(z)==99
    items=list(fresh.values());random.Random(1225).shuffle(items);items.sort(key=lambda x:x['i'])
    for j,x in enumerate(items,1):add(o/'blind.jsonl',dict(j=j,**x))
    write(o/'known.json',known)
    print(len(items),'new',len(set(v['key'] for v in z)),'unique')
if __name__=='__main__':run(Path(sys.argv[1]))
