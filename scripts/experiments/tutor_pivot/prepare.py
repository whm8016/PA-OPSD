"""Extract cross-student next-token proposals after a factual citation."""
from ..tutor_recover.study import PRE,rows,read,digest,add,write,elements,Tokenizer,TOK,exposed,hits,date,facts,Path,sys
from .boundary import eligible
from collections import defaultdict
HERE=Path(__file__).parent
A=PRE.parent/'tutor_admit_20261217_r1'
START=PRE/'weights01/live3/adapter_model.safetensors'
def cohort():
    raw=PRE/'panel01/train.jsonl'
    assert digest(raw)=='ca385f27539aa59fadb2dcfa82553caa140a2252031827903282ea2b74ae6843'
    src=A/'bank02/train.jsonl'
    assert digest(src)==read(A/'bank02/receipt.json')['files'][src.name]
    sources=rows(src)
    seen=exposed([e for t in sources for e in elements(t)])
    skip={x['i'] for r in (1,2,3) for x in read(PRE/f'fit01/result/live{r}_examples.json')}
    pool=[t for t in rows(raw) if t['i'] not in skip and any(facts(t)[1:]) and not any('image_' in e or hits(e,seen) for e in elements(t))]
    assert len(pool)==31 and len({facts(t)[0] for t in pool})==22
    assert len({t['id'].split('||')[0] for t in sources+pool})==55
    assert all(date(u)<date(elements(t)[0]) for t in pool+sources for u in elements(t)[1:])
    return sources,pool

def evidence(sources):
    tok=Tokenizer.from_file(str(TOK));out=[]
    for j,(stage,tag) in enumerate([('read01','parent_F'),('cycle01','live_F'),('cycle02','live_F')],1):
        path=A/stage/'result';f=path/(tag+'.jsonl')
        assert digest(f)==read(path/'done.json')['hashes'][f.name]
        assert read(path/'setup.json')['feedback']==12
        assert read(A/('audit_'+stage)/'ok.json')['passed']
        d=A/f'feedback0{j}'
        assert digest(d/'items.jsonl')==read(d/'receipt.json')['sha']
        by={x['i']:x for x in rows(d/'items.jsonl') if x['name']==tag}
        assert len(by)==24
        for t,x in zip(sources,rows(f),strict=True):
            v=by[t['i']];ids=x['tokens'];q,good,bad=facts(t)
            assert t['id']==x['id'] and x['prompt']==t['prompt']
            assert x['content']==v['text']==tok.decode(ids,skip_special_tokens=True)
            n=next((i for i in range(1,min(len(ids),36)) if eligible(tok.decode(ids[:i]),good,bad)),None)
            out.append(dict(i=t['i'],q=q,version=j,token=ids[n] if n else None,index=n,
                first=tok.decode(ids[:n]) if n else '',text=x['content'],code=v['code'],
                ok=v['ok'],assume=v['assume'],math=v['math'],use=v['use'],direct=v['direct']))
    return out

def select(ev,until,tok):
    buckets=defaultdict(lambda:defaultdict(list))
    for x in ev:
        if x['version']<=until and x['token'] is not None:buckets[x['token']][x['i']].append(x)
    metrics=[]
    for token,people in buckets.items():
        if len(people)<4:continue
        fields={k:sum(sum(x[k] for x in vs)/len(vs) for vs in people.values()) for k in ('ok','math','assume','use','direct')}
        score=(fields['ok']+1)/(len(people)+2)
        metrics.append(dict(token=token,stem=tok.decode([token]),n=len(people),score=score,**fields))
    return sorted(metrics,key=lambda x:(-x['score'],-x['n'],x['token']))

def prepare(o):
    src,ts=cohort();ev=evidence(src);tok=Tokenizer.from_file(str(TOK))
    scores=[select(ev,j,tok) for j in range(1,4)]
    policy=dict(plain=None,initial=scores[0][0]['token'],pooled=scores[2][0]['token'])
    assert len(set(policy.values()))==3
    print('policy',policy,'events',sum(x['index'] is not None for x in ev))
    for i,ls in enumerate(scores):print(i+1,[(x['stem'],x['n'],round(x['score'],3)) for x in ls])
    assert digest(START)==read(A/'read01/result/config.json')['parent']
    o.mkdir();write(o/'scores.json',scores)
    for x in ev:add(o/'sources.jsonl',x)
    for t in ts:add(o/'pool.jsonl',t)
    for t,y in zip(src[:12],rows(A/'read01/result/parent_F.jsonl')[:12],strict=True):
        add(o/'replay.jsonl',dict(**t,expected=y['tokens']))
    write(o/'manifest.json',dict(files={x.name:digest(x) for x in o.iterdir()},parent=digest(START),seed=1216,
        stage=o.name.removesuffix('_in'),api=0,lr=0,steps=0,policy=policy,batch=12,limit=192,
        code={name:digest(HERE/name) for name in ('worker.py','boundary.py','prepare.py')},plan=digest(o.parent/'准入.md')))
if __name__=='__main__':prepare(Path(sys.argv[1]))
