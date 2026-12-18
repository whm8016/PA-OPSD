from .locked import *
from ..tutor_admit.assess import blind
from ..tutor_order.audit import diagnose
from ..tutor_claim.audit import verify_output
def proposed(b):return inputs(b,'gate','advice02',['generic','skill'])
def make_inputs(o):
    b=o.parent;v=proposed(b);ts=data(b)['gate']
    replay=[dict(**t,expected=x['tokens']) for t,x in zip(ts,rows(b/'fit01/result/gate.jsonl'),strict=True)]
    o.mkdir()
    for k,items in dict(replay=replay,**v).items():
        for t in items:add(o/(k+'.jsonl'),t)
    write(o/'manifest.json',dict(files={f.name:digest(f) for f in o.iterdir()},code={'worker.py':digest(HERE/'worker.py')},plan=digest(b/'准入.md'),
        extra=digest(b/'保留首句.md'),parent=digest(START),seed=1216,lr=0,api=0,steps=0,stage=o.name.removesuffix('_in'),arms=list(v),bs=8,replay_bs=8,limit=192))
def audit(o,stage):
    b=o.parent;root=b/stage;d=root/'result';src=b/(stage+'_in')
    assert read(root/'returned.json')==dict(rc='0',sha=digest(root/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert m['extra']==digest(b/'保留首句.md') and m['plan']==c['plan']==digest(b/'准入.md')
    assert c['input']==digest(src/'manifest.json') and c['stage']==m['stage']==stage
    assert done['entry']==m['code']['worker.py']==digest(root/'worker.py')==digest(HERE/'worker.py')
    assert m['parent']==digest(START)==c['parent'] and done['api']==done['steps']==c['lr']==0
    assert done['bs']==8 and done['penalty']==1.05
    for k in ['seed','base','bf16','torch','tf','peft','code']:assert c[k]==read(b/'fit01/result/config.json')[k]
    for path,values in [(src,m['files']),(d,done['sha'])]:
        for k,h in values.items():assert digest(path/k)==h
    ts=data(b)['gate'];tok=Tokenizer.from_file(str(TOK));ys={}
    for t,y,x in zip(ts,rows(d/'replay.jsonl'),rows(b/'fit01/result/gate.jsonl'),strict=True):
        verify_output(t,y,tok,192);assert y['tokens']==x['tokens']
    rates={}
    for k,v in proposed(b).items():
        assert v==rows(src/(k+'.jsonl'));ys[k]=rows(d/(k+'.jsonl'))
        matched=[]
        for u,t,x in zip(ts,v,ys[k],strict=True):
            assert u['public']==t['public'][:2]
            verify_output(t,x,tok,192)
            matched.append(t['public'][-1]['content'].split('\n',1)[1]==x['content'])
        rates[k]=dict(same=sum(matched),n=len(matched),empty=sum(not x['content'] for x in ys[k]))
    o.mkdir();diagnose(o,ts);blind(o,ts,ys);write(o/'copy.json',rates);print(rates)
if __name__=='__main__':{'make':make_inputs,'audit':audit}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
