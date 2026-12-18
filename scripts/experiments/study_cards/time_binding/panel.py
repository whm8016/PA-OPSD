from .pack import *
import random

def run(out):
    out.mkdir()
    p=BASE/'probe_panel01'
    m=load(PACK/'manifest.json')
    assert sha(PACK/'train.jsonl')==m['train'] and sha(PACK/'public.jsonl')==m['dev']
    train=read(PACK/'train.jsonl')
    dev=read(PREV/'clockpanel01/original.jsonl')
    assert len(train)==420 and len(dev)==140 and len({x['id'].split('||')[0] for x in train+dev})==560
    assert not {q(split(x)[0]) for x in train}&{q(split(x)[0]) for x in dev}
    for a,b in zip(dev,read(PACK/'public.jsonl'),strict=True):
        assert (a['id'],a['public'])==(b['id'],b['public'])
    assert TRAIN[0].name=='uniform' and sha(TRAIN[0]/'rollouts.jsonl')==m['sources']['uniform']['rollouts']
    old={t['id']:t for t in read(TRAIN[0]/'rollouts.jsonl')}
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    data=[]
    for j,x in enumerate(train):
        if not (select(x) or {}).get('strict'):continue
        z=dict(id=x['id'],public=x['public'],prompt=prompt(tok,x['public']),j=j,q=q(split(x)[0]))
        assert old[z['id']]['prompt']==z['prompt']
        case=[]
        for k in KEYS:
            a=alter(z,k,tok)
            assert a['strict'] and a['i']==(select(z)['k'] if k in KEYS[2:] else 0)
            target='小同学，'+('刚才' if a['near'] else '之前')+'你在['+a['right']+']'
            ids=tok.encode(target,add_special_tokens=False).ids
            assert ids[:6]==[30709,101181,3837,105189 if a['near'] else 101056,107740,58] and ids[-1]==60
            case.append(dict(a,tokens=ids))
        assert case[0]['tokens']==case[2]['tokens']!=case[1]['tokens']==case[3]['tokens']
        data.append(dict(id=z['id'],q=z['q'],options=case))
    assert len(data)==42
    random.Random(1216).shuffle(data)
    write(out/'train.jsonl',data)
    write(out/'dev.jsonl',dev)
    for k in KEYS:
        f=p/(k+'.jsonl')
        assert sha(f)==load(p/'manifest.json')['files'][f.name]
        write(out/f.name,read(f))
    save(out/'manifest.json',dict(code=sha(Path(__file__)),seed=1216,views=KEYS,lr=1e-5,plan=sha(BASE/'预案.md'),
        files={f.name:sha(f) for f in out.iterdir()},sources=[m['train'],m['dev'],m['sources']['uniform']['rollouts']]))
    print(len(data),len(set(x['q'] for x in data)),len(dev))
if __name__=='__main__':run(BASE/sys.argv[1])
