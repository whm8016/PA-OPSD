"""First mention audit on the entire public timeline; no training or grader."""
from .compare import *
from ..math_weight.chronology import check,summary,src,packet,data
def run(out,folder):
    out.mkdir();data.verify(src)
    pairs=BASE/folder/'paired.jsonl'
    assert load(BASE/folder/'verified.json')['hashes']['paired.jsonl']==sha(pairs)
    rows=[]
    for x,t,p in zip(read(BASE/'full_panel01/dev.jsonl'),read(pairs),read(src/data.DEV_PROMPTS),strict=True):
        assert x['id']==t['id']==p['sample_id']
        cur,hist=packet.tb.cc.unpack(dict(sample_id=t['id'],messages=p['messages'][:2]))
        now,c,_=split(x)
        assert q(cur)==q(now)==t['q'] and date(cur)==date(now)
        assert all(date(h)<=date(cur) for h in hist)
        assert all(any(q(h)==q(v) and date(h)==date(v) and h.splitlines()[-1]==v.splitlines()[-1] for h in hist) for v in c[H])
        y=dict(id=t['id'],q=t['q'],number=t['number'],current=cur)
        for a in ARMS:
            y[a]=check(x,t[a]['text'],hist)
            assert y[a]['hit']==t[a]['hit'] and (y[a]['hit'] and y[a]['raw_stale'])==t[a]['stale']
        rows.append(y)
    write(out/'checked.jsonl',rows)
    res=summary(rows,ARMS,[('fixed','uniform'),('mixed','uniform')])
    save(out/'stats.json',res);print(res['totals'])
    save(out/'done.json',dict(source=sha(pairs),public=sha(src/data.DEV_PROMPTS),code=sha(Path(__file__)),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
