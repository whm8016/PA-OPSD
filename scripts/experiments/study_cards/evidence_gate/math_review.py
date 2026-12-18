"""Present archived production responses by question before viewing scores."""
from .panel import BASE,verify,sha,Path,read,write,save,sys,load
from .blind import key
import random
def run(out):
    out.mkdir()
    rng=random.Random(1217)
    s=BASE/'blind01'
    f=BASE/'audit_full01'
    assert verify(s)['source']==sha(f/'verified.json')
    assert load(f/'verified.json')['hashes']['paired.jsonl']==sha(f/'paired.jsonl')
    data=read(f/'paired.jsonl')
    drafts=[];links=[]
    for row in read(s/'anonymous.jsonl'):
        if row['image'] or not row['label'].endswith('a'):continue
        i=int(row['label'][:-1])
        x=data[i-1]
        assert x['number']==i and row['current'].startswith('['+x['q']+']')
        groups={}
        for a in ['uniform','plain','paired']:
            groups.setdefault(x[a]['text'],[]).append(a)
        seq=list(groups)
        rng.shuffle(seq)
        for j,t in enumerate(seq):
            z=dict(label=str(i)+'abc'[j],digest=key(t))
            drafts.append(dict(**z,current=row['current'],text=t))
            links.append(dict(**z,number=i,sources=groups[t]))
    assert sum(len(x['sources']) for x in links)==60
    write(out/'drafts.jsonl',drafts);write(out/'links.jsonl',links)
    save(out/'done.json',dict(plan=sha(BASE/'原卡数学复核.md'),source=sha(f/'verified.json'),code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(len(drafts),sha(out/'drafts.jsonl'))
if __name__=='__main__':run(BASE/sys.argv[1])
