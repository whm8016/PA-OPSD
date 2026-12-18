from .bank import *
from ..tutor_branch import paths
from ..tutor_branch.source import HIST,key
from collections import Counter
def run(o):
    o.mkdir();b=o.parent;src=b/'blind01'
    marked=read(b/'temporal_marks.json')
    known=read(src/'known.json')
    blind=rows(src/'blind.jsonl')
    assert set(marked)=={str(v['j']) for v in blind}
    for t in blind:
        assert t['key'] not in known
        known[t['key']]=marked[str(t['j'])]
    ts={v['i']:v for v in rows(B/'source01/people.jsonl')}
    timeline=HIST+('cycle01','cycle02','cycle03')
    tok=Tokenizer.from_file(str(TOK))
    bank={};pool={x['i'] for x in rows(src/'raw.jsonl')}
    assert len(pool)==33
    for v in rows(B/'source01/raw.jsonl')+rows(src/'raw.jsonl'):
        if v['arm'] not in timeline or v['i'] not in pool:continue
        assert key(v['i'],v['text'])==v['key'] and tok.decode(v['tokens'])==v['text']
        code,reason=known[v['key']]
        assert code in ('ok','M','A','AM','unclear')
        bank[v['i'],v['arm']]=dict(v,code=code,note=reason)
    assert len(bank)==231
    fixed={v['i']:v for v in read(B/'probe01_in/pairs.json')}
    assert set(fixed)<=pool
    out=[]
    original=paths.HIST
    try:
        paths.HIST=timeline
        for n in range(4,7):
            for i in sorted(pool):
                prior=[bank[i,k] for k in timeline[:n]]
                actual=bank[i,timeline[n]]
                item=dict(i=i,q=ts[i]['current'],cycle=n-3,actual=paths.status(actual),code=actual['code'],reason=actual['note'],text=actual['text'],new=actual['key'] not in {v['key'] for v in prior})
                for tag,history in [('fixed',prior[:4]),('rolling',prior[-4:]),('all',prior),('previous',prior[-1:])]:
                    if tag=='previous':
                        side={'ok':'win','bad':'lose','unclear':'none'}[paths.status(history[-1])];p=None
                    else:
                        p=paths.best(ts[i],history,tok)
                        if tag=='fixed' or n==4:assert p==fixed.get(i)
                        side=paths.classify(actual,p)
                        if p:assert all(timeline.index(p[k])<n for k in ['pos','neg'])
                    row=dict(item,tag=tag,side=side,pair=p)
                    out.append(row);add(o/'predictions.jsonl',row)
    finally:paths.HIST=original
    counts={}
    for scope,z in [('all',out),('late',[r for r in out if r['cycle']>=2]),('late_new',[r for r in out if r['cycle']>=2 and r['new']])]:
        counts[scope]={}
        for tag in ['fixed','rolling','all','previous']:
            xs=[r for r in z if r['tag']==tag]
            bins=Counter((x['side'],x['actual']) for x in xs)
            got=[(x['cycle'],x['i']) for x in xs if x['side']=='lose' and x['actual']=='bad']
            d=dict(n=len(xs),errors=sum(r['actual']=='bad' for r in xs),got=got,wrong=bins['lose','ok'],unclear=bins['lose','unclear'],matched=sum(x['side'] in ('win','lose') for x in xs),false_safe=bins['win','bad'],bins={'/'.join(k):v for k,v in bins.items()})
            counts[scope][tag]=d
            print(scope,tag,d['n'],d['errors'],len(got),d['wrong'],d['unclear'],d['matched'],d['false_safe'])
    write(o/'summary.json',dict(counts=counts,plan=digest(b/'跨代回放约定.md'),code=digest(__file__),marks=digest(b/'temporal_marks.json')))
if __name__=='__main__':run(Path(sys.argv[1]))
