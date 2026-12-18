"""Single-adapter two by two prompt intervention outside official evaluation."""
from .panel import *
from .compare import CUE
from ..time_binding.probe_stats import describe
import random,re
from collections import Counter
LABEL={'R':'Recall Failure','P':'Procedural Error'}
POLICY={'R':'Retrieval Practice','P':'Stepwise Scaffolding'}
SIDES=['RR','RP','PR','PP']
def make(x,k,blank,tok):
    u=strip(x,tok,blank)
    old=next(a for a,b in LABEL.items() if b==x['prediction'])
    suf=lambda v:LABEL[v[0]]+'\n教学策略：'+POLICY[v[1]]+'\n请直接写教学反馈。'
    assert split(u)[2]==suf(old*2)
    head=u['public'][1]['content'].removesuffix(suf(old*2))
    pub=[u['public'][0],dict(u['public'][1],content=head+suf(k))]
    z=dict(id=x['id'],prediction=x['prediction'],public=pub,prompt=prompt(tok,pub))
    assert split(z)[:2]==split(u)[:2] and split(z)[2]==suf(k)
    assert split(z)[0]==split(x)[0] and z['public'][0]==x['public'][0]
    return z
def build(out):
    out.mkdir()
    f=BASE/'fit01/result';p=BASE/'panel01'
    m=load(BASE/'audit_fit01/verified.json')
    assert m['ok'] and m['done']==sha(f/'done.json') and m['panel']==sha(p/'manifest.json')
    assert verify(f)['inputs']==m['panel']
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    dev=read(p/'dev.jsonl');blank=split(read(p/'train.jsonl')[0]['options'][2])[1]
    assert sha(p/'dev.jsonl')==load(p/'manifest.json')['files']['dev.jsonl']
    data=[];ids=[]
    rng=random.Random(1216)
    for j,x in enumerate(dev):
        if x['prediction'] not in LABEL.values():continue
        shift=rng.randrange(4)
        for k in SIDES[shift:]+SIDES[:shift]:
            data.append(make(x,k,blank,tok))
            ids.append([j,k])
    assert len(data)==408
    write(out/'data.jsonl',data)
    w=f/'paired'
    assert sha(w/'adapter_model.safetensors')==m['result']['paired']['weight']
    save(out/'manifest.json',dict(files={'data.jsonl':sha(out/'data.jsonl')},indices=ids,
        weight=sha(w/'adapter_model.safetensors'),cfg=sha(w/'adapter_config.json'),seed=1216,lr=0,
        plan=sha(BASE/'诊断与策略.md'),source=m['panel'],code=sha(Path(__file__))))
    print(len(data)//4,Counter(v['prediction'] for v in data[::4]))
def stats(rows):
    out={'n':len(rows),'questions':len({x['q'] for x in rows})}
    for measure in ['cue','number','recalled','specific']:
        v={k:[int(x[k][measure]) for x in rows] for k in SIDES}
        d=out[measure]={k:sum(y) for k,y in v.items()}
        for name,w in [('diagnosis',[.5,.5,-.5,-.5]),('policy',[.5,-.5,.5,-.5]),('interaction',[1,-1,-1,1])]:
            vals=[sum(z*h for z,h in zip(obs,w)) for obs in zip(*(v[k] for k in SIDES))]
            d[name]=describe(vals,[x['q'] for x in rows])
    return out
def audit(out,stage):
    out.mkdir()
    p=BASE/'factor_panel01';f=BASE/stage;o=f/'result'
    assert load(f/'returned.json')==dict(sha=sha(f/'return.tar'),rc='0')
    info=verify(o);cfg=load(o/'config.json')
    assert info['updates']==info['api']==cfg['lr']==cfg['prefix']==0 and cfg['dev']==16 and cfg['generation_batch']==8
    assert info['entry']==sha(Path(__file__).with_name('intervene.py')) and cfg['code'][0]==sha(f/'engine.py')
    m=load(p/'manifest.json');assert info['inputs']==cfg['input']==sha(p/'manifest.json')
    assert m['plan']==cfg['plan']==sha(BASE/'诊断与策略.md')
    assert m['weight']==info['weight']==sha(BASE/'fit01/result/paired/adapter_model.safetensors')
    assert m['files']['data.jsonl']==sha(p/'data.jsonl') and m['code']==sha(Path(__file__))
    assert m['source']==sha(BASE/'panel01/manifest.json')
    obs=read(o/'formal.jsonl');assert obs[:16]==read(o/'pilot.jsonl')
    dev=read(BASE/'panel01/dev.jsonl')
    blank=split(read(BASE/'panel01/train.jsonl')[0]['options'][2])[1]
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    table={}
    for (i,k),x,y in zip(m['indices'],read(p/'data.jsonl'),obs,strict=True):
        v=dev[i]
        assert x==make(v,k,blank,tok) and x['prompt']==y['prompt'] and x['id']==y['id']
        s=y['content'];assert tok.decode(y['tokens'])==s and len(y['tokens'])<=16
        t=table.setdefault(i,dict(number=i+1,q=v['q'],group=v['prediction']))
        assert k not in t
        t[k]=dict(text=s,cue=bool(CUE.search(s)),number=bool(re.search(r'\[\d+\]',s)),
                  recalled='回忆' in s,specific=bool(re.search('之前做过|刚才那道|之前在做|刚才你在',s)))
    rows=list(table.values())
    assert len(rows)==102 and all(all(k in t for k in SIDES) for t in rows)
    write(out/'paired.jsonl',rows)
    results={'all':stats(rows),**{k:stats([x for x in rows if x['group']==g]) for k,g in LABEL.items()}}
    for k,t in results.items():print(k,t['n'],[t['cue'][s] for s in SIDES],t['cue']['diagnosis']['mean'],t['cue']['policy']['mean'])
    save(out/'results.json',results)
    save(out/'done.json',dict(code=sha(Path(__file__)),source=sha(o/'done.json'),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    if len(sys.argv)==2:build(BASE/sys.argv[1])
    else:audit(BASE/sys.argv[1],sys.argv[2])
