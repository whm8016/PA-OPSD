"""Pair-first teaching record browser. Embedded data only, no network requests."""
from .panel import *
def render(o,report):
    b=o.parent;ts=group()[1];z=notes(b);meta=rows(b/'inputs01/overlap.jsonl')
    r=b/report
    assert digest(r/'all.jsonl')==read(r/'summary.json')['sha']
    by={(x['i'],x['name']):x for x in rows(r/'all.jsonl')}
    assert len(by)==120
    j={(x['i'],x['arm']):x for x in tasks(b)}
    cases=[]
    for num,(a,i,k) in enumerate(PAIRS):
        pair=dict(anchor=a,students=[])
        for pos in (num*2,num*2+1):
            t=ts[pos];ii=t['i'];v=meta[pos]
            assert ii in (i,k) and ii==v['i']
            old=next(e for e in elements(t)[1:] if q(e)==str(a))
            pair['old']=question(old);pair['right']=str(a) in facts(t)[1]
            stud=dict(meta=v,current=question(elements(t)[0]),context=elements(t),prediction=t['prediction'],arms={})
            for name in ARMS:
                x=by[ii,name]
                job=j.get((ii,name));foil=json.loads(job['messages'][1]['content']).get('对照') if job else None
                stud['arms'][name]=dict(text=x['text'],note=z.get((name,ii)),foil=foil,reason=x['reason'],code=x['code'],passed=x['target'],observed=x['explicit'])
            pair['students'].append(stud)
        cases.append(pair)
    o.mkdir()
    html=(HERE/'view.html').read_text('utf8')
    raw=json.dumps(cases,ensure_ascii=False).replace('<',r'\u003c')
    with (o/'同一道旧题.html').open('x',encoding='utf8') as h:h.write(html.replace('/*CASES*/',raw))
    write(o/'done.json',dict(cases=len(cases),sha=digest(o/'同一道旧题.html'),input=digest(r/'all.jsonl')))
if __name__=='__main__':render(Path(sys.argv[1]),sys.argv[2])
