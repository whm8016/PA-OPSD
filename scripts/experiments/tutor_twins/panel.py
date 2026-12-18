from .prepare import *
from ..tutor_claim.audit import verify_output
from ..tutor_admit.assess import blind
ARMS=['plain','anchor','single','shuffle','pair']
def notes(b):
    a=b/'prep01'
    assert tasks(b)==rows(a/'jobs.jsonl')
    assert digest(a/'answers.jsonl')==read(a/'done.json')['sha']
    out={}
    for job,x in zip(tasks(b),rows(a/'answers.jsonl'),strict=True):
        assert x['k']==job['k'] and x['ok']
        validate(x['value'],job)
        out[job['arm'],job['i']]=x['value']['note']
    assert len(out)==72
    return out
def panel(b):
    ts=group()[1];tok=Tokenizer.from_file(str(TOK));plans=notes(b)
    arms={k:[] for k in ARMS}
    for r,t in enumerate(ts):
        h=str(PAIRS[r//2][0]);guide='\n本次请明确说出旧题['+h+']的作答正误，并用这道旧题中的一个真实数量关系引导本题的下一步。不能臆测学生的做法。'
        for k in ARMS:
            tail='' if k=='plain' else guide
            if k in ('single','shuffle','pair'):
                tail+='\n以下是备课建议，须自行核实，只对学生作答。\n'+plans[k,t['i']]
            x=encode(t,tail,tok)
            assert x['public'][1:]==t['public'][1:] and len(x['prompt'])+192<=4096
            arms[k].append(x)
    orig=ROOT/'fit03'
    assert read(orig/'result/done.json')['sha']['plain.jsonl']==digest(orig/'result/plain.jsonl')
    replay=[]
    for t,x in zip(rows(ROOT/'fit03_in/check.jsonl')[:8],rows(orig/'result/plain.jsonl')[:8],strict=True):
        verify_output(t,x,tok,192)
        replay.append(dict(t,expected=x['tokens']))
    return dict(replay=replay,**arms)
def make(o):
    b=o.parent;arms=panel(b);o.mkdir()
    for name,ts in arms.items():
        for t in ts:add(o/(name+'.jsonl'),t)
    write(o/'manifest.json',dict(files={f.name:digest(f) for f in o.iterdir()},code={'worker.py':digest(HERE/'worker.py')},plan=digest(b/'准入.md'),
        parent=digest(START),seed=1216,lr=0,api=0,steps=0,stage=o.name.removesuffix('_in'),arms=ARMS,bs=8,replay_bs=8,limit=192))
    print({k:(len(ts),max(len(t['prompt']) for t in ts)) for k,ts in arms.items()})
def audit(o,stage):
    b=o.parent;r=b/stage;d=r/'result';a=b/(stage+'_in')
    m=read(a/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert read(r/'returned.json')==dict(sha=digest(r/'return.tar'),rc='0')
    assert c['code']==read(ROOT/'fit03/result/config.json')['code'] and c['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert c['parent']==m['parent']==digest(START) and c['seed']==m['seed']==1216
    assert c['input']==digest(a/'manifest.json') and c['stage']==m['stage']==stage
    assert done['entry']==digest(r/'worker.py')==m['code']['worker.py']==digest(HERE/'worker.py')
    assert m['plan']==c['plan']==digest(b/'准入.md') and m['arms']==ARMS
    assert c['lr']==done['steps']==done['api']==m['lr']==m['steps']==0
    assert done['bs']==m['bs']==8 and done['penalty']==1.05
    for name,h in m['files'].items():assert digest(a/name)==h
    for name,h in done['sha'].items():assert digest(d/name)==h
    tok=Tokenizer.from_file(str(TOK))
    data={}
    for name,ts in panel(b).items():
        assert rows(a/(name+'.jsonl'))==ts
        xs=rows(d/(name+'.jsonl'))
        for t,x in zip(ts,xs,strict=True):
            verify_output(t,x,tok,192)
            if name=='replay':assert x['tokens']==t['expected']
        if name!='replay':data[name]=xs
    o.mkdir()
    blind(o,group()[1],data)
if __name__=='__main__':{'make':make,'audit':audit}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
