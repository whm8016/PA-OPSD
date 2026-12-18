"""Group same-person verbatim drafts before presenting them to a reviewer."""
from .panel import *
from .compare import ORDER
from collections import Counter
import random,hashlib
def key(t):return hashlib.sha256(t.encode('utf8')).hexdigest()
def run(out,folder):
    out.mkdir()
    audit=BASE/folder
    v=load(audit/'verified.json')
    assert v['ok'] and v['hashes']['matched.jsonl']==sha(audit/'matched.jsonl')
    dev=read(BASE/'panel01/dev.jsonl')
    rng=random.Random(1216);texts=[];links=[]
    for row in read(audit/'matched.jsonl'):
        i=row['number']
        x=dev[i-1];cur=split(x)[0]
        assert row['id']==x['id']
        grouped={}
        for a in ORDER:
            t=row[a]['blank']['text']
            grouped.setdefault(t,[]).append(a)
        sequence=list(grouped)
        rng.shuffle(sequence)
        for j,t in enumerate(sequence):
            label=str(i)+'abcd'[j]
            texts.append(dict(label=label,current=cur,image='image_' in cur,digest=key(t),text=t))
            links.append(dict(number=i,label=label,digest=key(t),sources=grouped[t]))
    assert len({x['label'] for x in texts})==len(texts) and sum(len(y['sources']) for y in links)==128
    write(out/'anonymous.jsonl',texts);write(out/'links.jsonl',links)
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'复核口径.md'),source=sha(audit/'verified.json'),api=0,
        hashes={p.name:sha(p) for p in out.iterdir()}))
    print(len(texts),Counter(y['image'] for y in texts))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
