"""Compare the first cited historical event to the entire public event stream."""
from datetime import datetime
from .pack import *
from ...tutor_repair.task import split,q,date,H
from ..harness.features import src,packet,data
from ..lesson_rank.pack import NAMES
from ..lesson_rank.evaluate import bind
from .mechanism import stats

def check(x,t,hist):
    info=status(x,t)
    cur,card,_=split(x)
    now=datetime.fromisoformat(date(cur))
    ref=next((z for z in REF.finditer(t) if z[1]!=q(cur)),None)
    assert info['first']==(ref[1] if ref else None)
    before=t[max(0,ref.start()-15):ref.start()] if ref else ''
    just='刚才' in before
    def elapsed(events):
        ds=[datetime.fromisoformat(date(h)) for h in events if q(h)==info['first']]
        assert all(z<=now for z in ds)
        prior=[z for z in ds if z<now]
        return ((now-max(prior)).total_seconds() if prior else None),sum(z==now for z in ds)
    seconds,tied=elapsed(hist);limited,ct=elapsed(card[H])
    assert not ct and (limited is None or seconds is not None and seconds<=limited)
    stale=bool(just and seconds is not None and seconds>=86400 and not tied)
    return dict(**info,just=just,before=before,tied=tied,full=seconds,card=limited,
        stale=stale,hit_stale=info['hit'] and stale,clean=info['hit'] and not stale,
        week=stale and seconds>=7*86400,month=stale and seconds>=30*86400,
        raw_stale=just and limited is not None and limited>=86400,
        text=t,latest=[h for h in hist if q(h)==info['first'] and (now-datetime.fromisoformat(date(h))).total_seconds()==seconds])

def summary(rows,arms,comparisons):
    keys=['hit','just','raw_stale','stale','week','month','hit_stale','clean','outside','wrong','silent']
    totals={}
    for a in arms:
        v=[x[a] for x in rows]
        totals[a]={k:sum(t[k] for t in v) for k in keys}
        totals[a].update(tied=sum(bool(t['tied']) for t in v),visible=sum(t['card']!=None for t in v),
            newer=sum(t['card'] is not None and t['card']!=t['full'] for t in v))
    def same(t,a,b):
        v,w=t[a],t[b]
        return v['hit'] and w['hit'] and v['first']==w['first'] and v['full']>=86400 and not v['tied']
    tests={}
    for a,b in comparisons:
        s=[t for t in rows if same(t,a,b)]
        tests[a+'_'+b]=dict(common=len(s),left=sum(t[a]['stale'] for t in s),right=sum(t[b]['stale'] for t in s),
           left_only=sum(t[a]['stale'] and not t[b]['stale'] for t in s),
           right_only=sum(t[b]['stale'] and not t[a]['stale'] for t in s),
           both=sum(t[a]['stale'] and t[b]['stale'] for t in s),
           paired=stats([int(t[a]['stale'])-int(t[b]['stale']) for t in s],[t['q'] for t in s]) if s else None)
    nested={k:stats([sum(int(t[a][k])-int(t[b][k]) for a,b in comparisons)/len(comparisons) for t in rows],
              [t['q'] for t in rows]) for k in ['hit','hit_stale','stale','clean']}
    return dict(totals=totals,same=tests,delta=nested)
def run(out,extra=None):
    out.mkdir()
    plan=BASE/'时间检查.md'
    data.verify(src)
    ps=read(src/data.DEV_PROMPTS)
    raw=read(PACK/'public.jsonl');dev=read(BASE/'panel01/dev.jsonl')
    assert load(PACK/'manifest.json')['dev']==sha(PACK/'public.jsonl')
    assert len(raw)==len(dev)==len(ps)==140
    if extra:
        group=read(BASE/extra/'free.jsonl')
        arms=['parent','equal','math']
        pairs=[('math','equal')]
    else:
        arms=NAMES
        pairs=[(arms[0],arms[1]),(arms[2],arms[3])]
    rows=[]
    for j,(x,t,p) in enumerate(zip(raw,dev,ps,strict=True)):
        assert x['id']==t['id']==p['sample_id'] and t['public']==x['public']
        cur,hist=packet.tb.cc.unpack(dict(sample_id=t['id'],messages=p['messages'][:2]))
        card,history,_=split(x)
        assert q(cur)==q(card)==t['q'] and date(cur)==date(card)
        assert all(date(h)<=date(cur) for h in hist)
        assert all(any(q(h)==q(v) and date(h)==date(v) and h.splitlines()[-1]==v.splitlines()[-1] for h in hist) for v in history[H])
        if extra:
            assert group[j]['id']==x['id'] and group[j]['parent']['text']==x['texts'][0]
            texts=[group[j][a]['text'] for a in arms]
        else:texts=x['texts']
        record=dict(id=x['id'],j=j+1,q=t['q'],current=cur)
        for a,text in zip(arms,texts,strict=True):record[a]=check(x,text,hist)
        rows.append(record)
    write(out/'checked.jsonl',rows)
    res=summary(rows,arms,pairs)
    save(out/'stats.json',res)
    print(res['totals'],res['same'])
    if not extra:
        scores,ledger=bind(raw,load(PACK/'manifest.json'))
        by=[]
        for a in arms:
            for t in rows:
                v=scores[a].get(t['id'])
                by.append(dict(j=t['j'],arm=a,id=t['id'],score=v,ref=t[a]['first'],stale=t[a]['stale'],hit=t[a]['hit']))
        write(out/'scores.jsonl',by);save(out/'ledger.json',ledger)
    save(out/'done.json',dict(hashes={f.name:sha(f) for f in out.iterdir()},code=sha(Path(__file__)),api=0,
        source=sha(src/data.DEV_PROMPTS),plan=sha(plan),new=sha(BASE/extra/'free.jsonl') if extra else None))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],*sys.argv[2:])
