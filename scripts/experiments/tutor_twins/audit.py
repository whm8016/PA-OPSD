"""Recompute the split, temporal checks, actual prompts, adapter and all free generations."""
from .panel import *
from ..action_distillation.provenance import verified_base
from .materialize import pin,dest
from collections import Counter
def overlap(ts,perm):
    notes=[]
    for r,t in enumerate(ts):
        visible=[q(e) for e in elements(t)[1:]]
        a,b=ts[r^1],ts[perm[r]]
        notes.append(dict(i=t['i'],anchor=str(PAIRS[r//2][0]),current=facts(t)[0],seen=facts(t)[0] in visible,
            peer=facts(a)[0],peer_seen=facts(a)[0] in visible,shuffle=facts(b)[0],shuffle_seen=facts(b)[0] in visible))
    assert Counter(x['peer'] for x in notes)==Counter(x['shuffle'] for x in notes)
    both=[x['anchor'] for x in notes if x['seen'] or x['peer_seen'] or x['shuffle_seen']]
    for x in notes:x['clean']=x['anchor'] not in both
    return notes
def inputs(o):
    b=o.parent;d=b/'fit01_in';m=read(d/'manifest.json')
    assert m['plan']==digest(b/'准入.md') and digest(START)==m['parent']
    for name,ts in panel(b).items():
        fn=name+'.jsonl'
        assert digest(d/fn)==m['files'][fn] and rows(d/fn)==ts
    src,ts=group();perm=shuffled(ts)
    summary=overlap(ts,perm)
    o.mkdir()
    for x in summary:add(o/'overlap.jsonl',x)
    for x in src:add(o/'sources.jsonl',x)
    write(o/'skill.json',skill(b))
    proof=dict(input=digest(d/'manifest.json'),n=len(ts),n_pairs=len(ts)//2,questions=len(set(facts(t)[0] for t in ts)),source=len(src),
        complete_pairs=sum(t['clean'] for t in summary)//2,overlap=digest(o/'overlap.jsonl'),shuffled=perm,passed=True)
    print(proof);write(o/'passed.json',proof)
def local(o,stage):
    b=o.parent;r=b/stage;d=b/'fit01_in'
    c=read(r/'config.json');m=read(d/'manifest.json');done=read(r/'done.json')
    assert c['plan']==digest(b/'本地复核.md') and c['worker']==digest(HERE/'local.py')
    assert c['parent']==m['parent']==digest(START) and c['input']==digest(d/'manifest.json')==read(b/'inputs01/passed.json')['input']
    assert m['plan']==digest(b/'准入.md') and c['limit']==m['limit']==192
    assert c['base']==read(pin/'base_verification.json')==read(b/'base01/verified.json')
    assert c['lr']==done['steps']==done['api']==c['api']==c['steps']==0
    assert done['bs']==c['bs'] and c['bs'] in (1,2,4,8)
    for name,h in done['sha'].items():assert digest(r/name)==h
    tok=Tokenizer.from_file(str(TOK));data={}
    for name,ts in panel(b).items():
        if c['mode']=='pilot' and name!='replay':continue
        assert rows(d/(name+'.jsonl'))==ts
        xs=rows(r/(name+'.jsonl'))
        for t,x in zip(ts,xs,strict=True):
            verify_output(t,x,tok,192)
        if name=='replay':
            remote=read(r/'remote.json')
            for t,x,match in zip(ts,xs,remote,strict=True):
                assert match['equal']==(x['tokens']==t['expected'])
                assert x['tokens'][:match['prefix']]==t['expected'][:match['prefix']]
            print('remote matched',sum(x['equal'] for x in remote),'/',len(remote))
            if c['mode']=='pilot':
                assert xs==rows(r/'repeat.jsonl')
                o.mkdir()
                write(o/'passed.json',dict(n=len(xs),bs=c['bs'],same=True,config=digest(r/'config.json')))
                write(b/'pilot_ok.json',dict(name=stage,bs=c['bs'],code=c['worker'],sha=digest(r/'done.json')))
                return
            proof=read(b/'pilot_ok.json');old=b/proof['name']
            assert proof['sha']==digest(old/'done.json') and xs==rows(old/'replay.jsonl')
            previous=read(old/'config.json')
            assert all(c[k]==previous[k] for k in c if k not in ('mode','free'))
        else:data[name]=xs
    o.mkdir();blind(o,group()[1],data)
    write(o/'origin.json',dict(read=stage,sha=digest(r/'done.json')))
if __name__=='__main__':{'inputs':inputs,'local':local}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
