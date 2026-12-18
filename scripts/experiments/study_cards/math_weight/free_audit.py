"""Paired reference and history checks on every deployment answer."""
from .pack import *
from .mechanism import stats
from .time_audit import stream,replay,src,data,split,H
from ..lesson_rank.pack import OLD
def run(out,stage,mech,clock):
    out.mkdir()
    check=BASE/clock;trace=BASE/mech
    assert verify(check)['new']==sha(trace/'free.jsonl')
    dev=read(BASE/'panel01/dev.jsonl')
    arms=['parent','equal','math']
    text=read(trace/'free.jsonl');timed=read(check/'checked.jsonl')
    assert len(text)==140
    scores=[]
    for d,x,t,p in zip(dev,text,timed,read(src/data.DEV_PROMPTS),strict=True):
        assert d['id']==x['id']==t['id']==p['sample_id']
        head,raw,_=split(d)
        event=stream(p)
        v=dict(id=t['id'],q=t['q'],j=t['j'])
        for k in arms:
            a=x[k];b=t[k]
            assert a['text']==b['text']
            copy=replay(b['text'],event,raw[H])
            assert all(b[z]==w for z,w in copy.items())
            v[k]=dict(hit=a['hit'],silent=a['silent'],wrong=a['wrong'],outside=a['outside'],unfinished=a['unfinished'],
               conflict=b['stale'],clean=b['clean'],length=a['n'],first=a['first'])
        scores.append(v)
    write(out/'cases.jsonl',scores)
    results={}
    for a,b in [('math','equal'),('math','parent'),('equal','parent')]:
        delta={}
        for f in ['hit','clean','silent','wrong','outside','conflict','unfinished','length']:
            delta[f]=stats([int(t[a][f])-int(t[b][f]) for t in scores],[t['q'] for t in scores])
        tab=Counter()
        def category(v):
            return 'correct' if v['hit'] else 'absent' if v['silent'] else 'other'
        for t in scores:tab[category(t[b])+'_'+category(t[a])]+=1
        results[a+'_'+b]=dict(delta=delta,table=tab)
    save(out/'stats.json',results)
    save(out/'done.json',dict(code=sha(Path(__file__)),job=sha(BASE/stage/'result/done.json'),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
    for k,v in results.items():print(k,v['table'],v['delta']['hit'])
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],*sys.argv[2:])
