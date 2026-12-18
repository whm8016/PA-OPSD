"""Post hoc complete coverage of remaining text-only questions, anonymous within person."""
from .compare import *
def run(out):
    out.mkdir()
    p=BASE/'compare01'
    assert read(p/'done.json')['hashes']['paired.jsonl']==sha(p/'paired.jsonl')
    rng=random.Random(417)
    total=0
    for x,y in zip(rows(p/'paired.jsonl'),rows(BASE/'panel01/dev.jsonl'),strict=True):
        assert x['id']==y['id']
        cur=split(y)[0]
        if x['review'] or 'image_' in cur:continue
        groups=defaultdict(list)
        for a in ARMS:groups[x[a]['text']].append(a)
        texts=list(groups)
        rng.shuffle(texts)
        for j,t in enumerate(texts):
            key=str(x['number'])+'abc'[j]
            h=hashlib.sha256(t.encode()).hexdigest()
            add(out/'blind.jsonl',dict(key=key,question=cur.split('知识点:')[0],text=t,sha=h))
            add(out/'links.jsonl',dict(key=key,sha=h,arms=groups[t]))
        total+=1
    assert total==48
    print(total,len(rows(out/'blind.jsonl')),sha(out/'blind.jsonl'))
    save(out/'done.json',dict(source=sha(p/'done.json'),code=sha(__file__),rule=sha(BASE/'复核口径.md'),
          prior=sha(BASE/'labels01/done.json'),api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
