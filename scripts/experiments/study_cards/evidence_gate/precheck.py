"""Exercise planned measures on archived controls; never fabricate new-arm results."""
from .compare import *
import random
def run(out):
    out.mkdir()
    assert verify(CV/'probe_stats03')['source']==sha(CV/'probe02/result/done.json')
    raw=read(CV/'probe_stats03/paired.jsonl')
    dev=read(BASE/'panel01/dev.jsonl')
    refs=read(TB/'limits03/paired.jsonl')
    pool={}
    totals={a:Counter() for a in ORDER[:2]}
    for j,(x,g,t) in enumerate(zip(dev,refs,raw,strict=True)):
        assert x['id']==g['id']==t['id']
        if t['already_empty']:continue
        pool.setdefault(t['q'],[]).append(j)
        for a in ORDER[:2]:
            total=measures(t[a],set(g['ref']),facts(x)[1])
            totals[a].update(total)
    rng=random.Random(1216)
    sample=rng.sample([rng.choice(pool[k]) for k in sorted(pool)],32)
    assert len({dev[j]['q'] for j in sample})==len(sample)==32
    key=read(BASE/'panel01/train.jsonl')[0]['options'][2]
    blank=split(key)[1]
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    pairs=[]
    for j in sample:
        x=dev[j]
        y=strip(x,tok,blank)
        assert split(x)[::2]==split(y)[::2] and x['public'][0]==y['public'][0]
        assert split(x)[1][H] and not split(y)[1][H]
        pairs.append(dict(number=j+1,q=x['q'],id=x['id'],image='image_' in split(x)[0],
            original=len(x['prompt']),blank=len(y['prompt'])))
    print(len(pairs),sum(x['image'] for x in pairs),max(x['original'] for x in pairs))
    print({a:{k:z[k] for k in ['same','no_id','joint','strict','switch']} for a,z in totals.items()})
    save(out/'done.json',dict(code=sha(Path(__file__)),api=0,panels=sha(BASE/'panel01/manifest.json'),
        plan=sha(BASE/'全文预案.md'),indices=sample,pairs=pairs,prior=totals))
if __name__=='__main__':run(BASE/sys.argv[1])
