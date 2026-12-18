"""Joint per-person switches. Reject the old current ID as a valid prior in the stricter comparison."""
from .stats import *
def run(out,stage,replay):
    out.mkdir()
    assert verify(BASE/stage)['api']==0 and verify(TB/'limits03')
    rep=load(BASE/replay/'done.json')
    assert rep['source']==sha(BASE/stage/'done.json')
    items=read(BASE/stage/'paired.jsonl')
    rows=[]
    for x,j,u in zip(items,read(TB/'limits03/paired.jsonl'),read(TB/'full_panel01/dev.jsonl'),strict=True):
        assert x['id']==j['id']==u['id'] and x['q']==j['q']==facts(u)[0]
        if x['already_empty']:continue
        good=facts(u)[1]
        z={k:x[k] for k in ['number','q','stem']}
        z.update(novel=x['number'] in rep['novel'],possible=j['possible'],available=j['available'],
                 repeated=x['q'] in {q(t) for t in split(u)[1][H]})
        for a in ARMS:
            vis=[x[a]['visible'+k] for k in '27']
            emp=[x[a]['empty'+k] for k in '27']
            accurate=all(v['hit'] and v['first'] in good for v in vis)
            matched=all(v['exposed'] and v['first'] in j['ref'] and v['first']!=x['q'] for v in vis)
            assert not matched or j['available']
            same=accurate and vis[0]['first']==vis[1]['first']
            follows=all(v['adjacent'] for v in emp)
            z[a]=dict(accurate=accurate,matched=matched,same=same,follows=follows,switch=accurate and follows,
                strict=same and follows,ref=matched and follows)
        rows.append(z)
    assert len(rows)==136
    write(out/'switch.jsonl',rows)
    groups={'all':rows,'new':[x for x in rows if x['novel']],'available':[x for x in rows if x['available']],
        'overlap':[x for x in rows if x['possible']],'no_overlap':[x for x in rows if not x['possible']],
        'no_repeat':[x for x in rows if not x['repeated']]}
    summary={}
    for k,g in groups.items():
        rec=summary[k]=dict(n=len(g),questions=len({t['q'] for t in g}))
        for a in ARMS:rec[a]={name:sum(t[a][name] for t in g) for name in rows[0][a]}
        d=[int(x['fixed']['strict'])-int(x['uniform']['strict']) for x in g]
        rec['diff']=describe(d,[x['q'] for x in g])
        print(k,len(g),*[list(rec[a].values()) for a in ARMS])
    save(out/'results.json',summary)
    save(out/'done.json',dict(api=0,code=sha(Path(__file__)),plan=sha(BASE/'交叉检查.md'),source=sha(BASE/stage/'done.json'),hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
