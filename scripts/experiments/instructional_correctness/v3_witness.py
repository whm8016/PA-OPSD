"""Measure how often the original answer, quoted result and exact event can be joined.
Keep the model alert separate. This layer is an offline verifier of an extracted claim."""
from collections import Counter
from .v3_input import Path,sys,get,save,write,many,sha,re,pack,event_cards
from .v3_metrics import tab
POSITIVE=r'做对|答对|算对|解对'
def positive(q):
    # Only a lexical evidence test; the separately prepared set identifies real historical assertions.
    return bool(re.search(POSITIVE,q)) and not re.search(
        r'(?:还没|没有|没|未|不|一定能|肯定能|可以|能不能|是否|如果).{0,2}(?:做对|答对|算对|解对)|(?:做对|答对|算对|解对)(?:了)?(?:吗|没|[?？])',q)
def anchor(r,c):
    bypos={e['pos']:e['text'] for e in event_cards(r['card'])}
    ps=c['pos']
    if c['kind']!='outcome' or len(ps)!=1 or ps[0] not in bypos:return None
    q=c['quote']
    if not q.strip() or r['reply'].count(q)!=1 or not positive(q):return None
    old=bypos[ps[0]]
    assert old.endswith(('正确','错误'))
    return dict(pos=ps[0],text=q,wrong=old.endswith('错误'))
def assess(r,v):
    assert r['reply']==v['reply'] and r['i']==v['i']
    pos=v['event']['pos']
    assert dict((e['pos'],e['text'])for e in event_cards(r['card']))[pos]==v['event']['text']
    expected=v['flag']
    assert v['decision'].isdigit() and expected==v['event']['text'].endswith('错误')
    label='contradicted' if expected else 'supported'
    h=r['h']
    claims=h['result']['claims'] if h else []
    outcomes=[c for c in claims if c['kind']=='outcome']
    matched=[c for c in outcomes if pos in c['pos']]
    pred=[c for c in matched if c['status']==label]
    quotes=[c for c in pred if c['quote'].strip() and c['quote'] in r['reply']]
    check=[c for c in quotes if positive(c['quote'])]
    strict=[c for c in check if anchor(r,c)]
    spans=[w for c in outcomes if (w:=anchor(r,c))]
    true_anchor=[z for z in spans if z['pos']==pos]
    assert all(z['wrong']==expected for z in true_anchor)
    return dict(key=v['key'],arm=r['arm'],i=v['i'],expected_wrong=expected,
        ok=bool(h),has_outcome=bool(outcomes),position=bool(matched),same_verdict=bool(pred),
        verbatim=bool(quotes),positive_in_quote=bool(check),unique=bool(strict),
        anchored_position=bool(true_anchor),different_position=any(z['pos']!=pos for z in spans),
        other_alert=any(c['status']=='contradicted' for c in outcomes if pos not in c['pos']),
        pos=pos,event=v['event']['text'],reply=r['reply'],outcomes=outcomes,anchors=spans)
def run(out,tr,cal,pair):
    a=tr/'rows.jsonl';b=cal/'audit.jsonl';c=pair/'rows.jsonl'
    assert get(tr/'status.json')['outputs'][a.name]==sha(a)
    for f in [b,c]:assert get(f.parent/'summary.json')['files'][f.name]==sha(f)
    book={r['key']:r for r in many(a)}
    data=[r for r in many(b) if r['arm']=='cal']+many(c)
    assert len(data)==420 and len(book)==1120
    res=[];other=[]
    for r in data:
        arm=r['arm']
        key={'cal':'c1','raw':'r4','clean':'c4'}[arm]+'-'+str(r['i'])
        v=book[key]
        assert r['reply']==v['reply']
        if v['decision'].isdigit():res.append(assess(r,v))
        elif r['h']:
            for t in r['h']['result']['claims']:
                if (z:=anchor(r,t)):
                    other.append(dict(代码=key,原话=z['text'],位置=z['pos'],记录错误=z['wrong'],裁判判断=t['status'],
                         为何另列=v['reason'],首答=r['reply']))
    summary={}
    for arm in ['cal','raw','clean']:
        summary[arm]={}
        for flag in (True,False):
            part=[t for t in res if t['arm']==arm and t['expected_wrong']==flag]
            nums=Counter(k for t in part for k,y in t.items() if isinstance(y,bool) and y)
            summary[arm]['wrong' if flag else 'correct']=dict(n=len(part),counts=nums,
                failures=[t['i'] for t in part if not t['ok']],unproven=[t['i']for t in part if not t['unique']])
    assert len(res)==102 and sum(r['expected_wrong']for r in res)==20
    tab(out/'witness.csv',[dict(代码=t['key'],实际错误=t['expected_wrong'],位置=t['pos'],有返回=t['ok'],
        裁判提到正误=t['has_outcome'],位置命中=t['position'],位置及结论相符=t['same_verdict'],为原文=t['verbatim'],
        引文本身含肯定词=t['positive_in_quote'],引文及位置唯一=t['unique'],不读裁判结论可从位置与原句复核=t['anchored_position'],
        有其他位置=t['different_position'],事件=t['event'],判定=t['outcomes'],提取=t['anchors'],首答=t['reply'])for t in res])
    tab(out/'unmatched.csv',other,['代码','原话','位置','记录错误','裁判判断','为何另列','首答'])
    write(out/'rows.jsonl',res)
    save(out/'status.json',dict(n=len(res),summary=summary,other=len(other),paid=0,
        inputs={str(p):sha(p)for p in (a,b,c)},code=sha(Path(__file__)),files={p.name:sha(p)for p in out.iterdir() if p.suffix in ('.jsonl','.csv')}))
    print(pack(summary))
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/k for k in sys.argv[2:]))
