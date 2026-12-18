from .propose import *
from ..tutor_claim.audit import verify_output
from ..tutor_order.audit import diagnose
from ..tutor_admit.assess import blind
def run(o,stage):
    b=o.parent;root=b/stage
    assert read(root/'returned.json')==dict(rc='0',sha=digest(root/'return.tar'))
    src=b/(stage+'_in');d=root/'result';m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    ref=read(PV/'fit01/result/config.json')
    for k in ('parent','seed','base','code','torch','tf','bf16'):assert c[k]==ref[k]
    assert c['parent']==digest(START)==m['parent'] and c['stage']==m['stage']==stage
    assert c['input']==digest(src/'manifest.json') and c['plan']==digest(b/'准入.md')==m['plan']
    assert done['steps']==done['api']==c['lr']==0 and done['bs']==m['bs']==8 and done['penalty']==1.05
    assert done['entry']==digest(HERE/'worker.py')==digest(root/'worker.py')==m['code']['worker.py']
    for path,checks in [(d,done['sha']),(src,m['files'])]:
        for k,h in checks.items():assert digest(path/k)==h
    tok=Tokenizer.from_file(str(TOK))
    gs=data(b);ts=gs['gate']
    replay=rows(src/'replay.jsonl')
    expected=rows(PV/'fit01_in/replay.jsonl') if stage=='fit01' else [dict(**t,expected=x['tokens']) for t,x in zip(ts,rows(b/'fit01/result/gate.jsonl'),strict=True)]
    assert expected==replay
    for t,x in zip(replay,rows(d/'replay.jsonl'),strict=True):verify_output(t,x,tok,192);assert t['expected']==x['tokens']
    groups={k:gs[k] for k in ('gate','fit')} if stage=='fit01' else conditions(b)
    assert list(groups)==m['arms']
    values={};totals={}
    for k,vs in groups.items():
        assert vs==rows(src/(k+'.jsonl'))
        ys=rows(d/(k+'.jsonl'));values[k]=ys
        for j,(t,y) in enumerate(zip(vs,ys,strict=True)):
            verify_output(t,y,tok,192)
            if stage!='fit01':assert t['public'][1:]==ts[j]['public'][1:]
        totals[k]=dict(n=len(vs),empty=sum(not x['content'] for x in ys),limit=sum(len(x['tokens'])==192 for x in ys))
    o.mkdir();write(o/'totals.json',totals);diagnose(o,ts);print(totals)
    if stage=='fit01':write(o/'passed.json',dict(passed=True,receipt=digest(d/'done.json')))
    else:
        advice=suggestions(b,'advice01','gate')
        for k,ys in values.items():
            print('same',k,sum(y['content']==advice[t['i'],k] for y,t in zip(ys,ts)))
        blind(o,ts,dict(plain=rows(b/'fit01/result/gate.jsonl'),**values))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
