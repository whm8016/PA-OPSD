from .mine import *
import hashlib
from ..tutor_admit.plan import RULE
def panel24():
    ts=sorted(students(),key=lambda t:hashlib.sha256(('recover19|'+t['id']).encode()).hexdigest())
    selected=[];used=set()
    for t in ts:
        if facts(t)[0] in used:continue
        used.add(facts(t)[0]);selected.append(t)
    assert len(selected)==24
    return selected
def skillbank(b):
    out={};source0=jobs()
    for name,k in zip(['mine01','shuffle01','chrono01'],[1,2,3]):
        d=b/name;j=source0[k-1]
        assert read(d/'config.json')['inputs']==digest(d/'jobs.jsonl')
        assert rows(d/'jobs.jsonl')==(source0 if k==1 else [j])
        logs=rows(d/'log.jsonl')
        assert 0<len(logs)==len(rows(d/'attempts.jsonl'))<=3 and all(x['k']==k for x in logs)
        if (d/'done.json').exists():
            assert read(d/'done.json')['sha']==digest(d/'answers.jsonl')
            z,=rows(d/'answers.jsonl');assert z['k']==k and z['ok']
            v=z['value'];verify(v,j)
            assert v==json.loads(read(d/'records'/z['source'])['content'])
            out[j['kind']]=v
        else:
            assert len(logs)==3 and not any(z['ok'] for z in logs)
            out[j['kind']]=None
    return out
def tails(cards):
    rule='\n'+RULE
    out=dict(plain='',principle=rule)
    for kind,card in cards.items():
        out[kind]=rule
        if card:out[kind]+='\n教研笔记（只在适用时参考）\n'+'\n'.join(k+'　'+card[field] for field,k in zip(KEYS,['适用','做法','例外','推荐说法','避免说法']))
    return out
def pack(o,choose=skillbank,prompts=tails):
    b=o.parent;ts=panel24();cards=choose(b);tok=Tokenizer.from_file(str(TOK))
    o.mkdir();write(o/'cards.json',cards)
    for v in source():add(o/'source.jsonl',v)
    for kind,tail in prompts(cards).items():
        for t in ts:
            z=encode(t,tail,tok)
            assert len(z['prompt'])+192<=4096 and t['public'][1:]==z['public'][1:]
            add(o/(kind+'.jsonl'),z)
    ref=ORDER/'fit05/result';orig=rows(ORDER/'fit05_in/hold.jsonl')[:16]
    for t in orig:add(o/'replay.jsonl',t)
    versions=read(b/'binding.json')['versions']
    for k,h in versions.items():
        assert h==read(ref/(k+'_receipt.json'))['sha']==digest(ORDER/'weights/pull05'/k/'adapter_model.safetensors')
        assert digest(ref/(k+'.jsonl'))==read(ref/'done.json')['hashes'][k+'.jsonl']
        for t,v in zip(orig,rows(ref/(k+'.jsonl'))[:16],strict=True):
            assert t['id']==v['id'];add(o/('expected_'+k+'.jsonl'),v['tokens'])
    m=dict(seed=1216,stage=o.name.removesuffix('_in'),versions=versions,parent=digest(PRE/'weights01/live3/adapter_model.safetensors'),
        plan=digest(b/'准入.md'),compile=digest(b/'动作版.md'),source=digest(b/'方案.md'),api=0,steps=0,limit=192,batch=12,arms=ARMS,disabled=[k for k,v in cards.items() if not v],
        files={f.name:digest(f) for f in o.iterdir()},code={'worker.py':digest(HERE/'worker.py')})
    write(o/'manifest.json',m);print(len(ts),m['disabled'])
if __name__=='__main__':pack(Path(sys.argv[1]))
