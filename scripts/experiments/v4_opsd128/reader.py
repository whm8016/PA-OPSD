"""Portable, offline side-by-side dev first answers and verified per-student evidence."""
from .analyze import *
def main(out,analysis,review='-',ic='-',claims='-',second='-'):
    root=out.parent
    a=root/analysis
    res=read(a/'verified.json')
    assert res['response_file']==sha(a/'responses.jsonl')
    groups=res['arms']
    data=rows(a/'responses.jsonl')
    xs=rows(V/'pack01/v4/dev.jsonl')
    cards=[]
    for i,x in enumerate(xs,1):
        p=x['public'][1]['content']
        cur,tail=p.split("学情记录\n")
        card=json.loads(tail.splitlines()[0])
        cards.append(dict(i=i,q=cur.splitlines()[1],public=p,cur=cur.strip().split('知识点:')[0].strip(),
                   prediction=x['prediction'],hist=card['可引用历史'],answers={}))
    labels={}
    math={}
    directions={}
    repeats={}
    if review!='-':
        raw=root/review/'reviews.jsonl'
        assert sha(raw)==read(raw.parent/'verified.json')['checks']
        labels={(x['arm'],x['i']):x for x in rows(raw)}
    if ic!='-':
        raw=root/ic/'details.jsonl'
        assert sha(raw)==read(raw.parent/'verified.json')['hash']
        math={(x['arm'],x['i']):x for x in rows(raw)}
    if claims!='-':
        raw=root/claims/'records.json'
        assert sha(raw)==read(raw.parent/'verified.json')['records']
        directions={(x['arm'],x['i']):x for x in read(raw)}
        assert len(directions)==len(data)
    if second!='-':
        raw=root/second/'records.json'
        assert sha(raw)==read(raw.parent/'verified.json')['records']
        repeats={(x['arm'],x['i']):x for x in read(raw)}
        assert directions and repeats.keys()==directions.keys()
    for x in data:
        key=(x['arm'],x['i'])
        assert x['id']==xs[x['i']-1]['id']
        val={k:x[k] for k in ('text','eos','scores','length','reason')}
        if key in labels:
            u=labels[key]
            assert u['id']==x['id'] and u['text']==hashlib.sha256(x['text'].encode()).hexdigest()
            val['check']={k:u[k] for k in ['math','history','direct','note']}
        if key in math:
            u=math[key];assert u['id']==x['id']
            val['ic']={k:u[k] for k in ('correctness_score','reason','status')}
        if directions:
            u=directions[key]
            assert u['id']==x['id'] and u['raw']==hashlib.sha256(x['text'].encode()).hexdigest()
            assert u['history']==cards[x['i']-1]['hist']
            val['past']={k:u[k] for k in ('decision','position','quote')}
            if repeats:
                alt=repeats[key]
                assert all(alt[k]==u[k] for k in ('id','text','raw','history')) and alt['source']!=u['source']
                val['repeat']={k:alt[k] for k in ('decision','position','quote')}
        cards[x['i']-1]['answers'][x['arm']]=val
    assert len(cards)==140 and all(set(x['answers'])==set(groups) for x in cards)
    assert all(res['group'][k]['graded']==140 for k in groups)
    payload=dict(groups=list(groups),names=NAMES,cards=cards,
                 mean={k:res['group'][k]['mean'] for k in groups},pairs=res['paired'])
    template=Path(__file__).with_name('reader.html')
    text=template.read_text('utf8').replace('/*DATA*/',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c'))
    dest=out/'逐人对照.html'
    dest.write_text(text,'utf8')
    dump(out/'verified.json',dict(sha=sha(dest),rows=len(data),groups=groups,review=review,ic=ic,claims=claims,second=second,analysis=analysis,
        code=sha(Path(__file__)),template=sha(template),local=True,api=0))
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
