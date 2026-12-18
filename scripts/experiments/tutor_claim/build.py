"""Use only audited, unaltered trainee utterances. No hand-authored completions."""
from ..tutor_separate.audit import Tokenizer,TOK,PRE,rows,read,digest,write,add,exposed,elements,hits,facts,Path,random,split,H,q,sys
import re
S=Path(__file__).parent
LAST=PRE.parent/'tutor_separate_20261217_r1'
# Positive stops, and the two erroneous spans inside actual rejected responses.
SPEC={
186:((75,'还是32块'),(76,'算出“现在的和”是32+4=36'),(72,'(32 - 4) = 大朋')),
322:((127,'站成一排'),(131,'第1个位置有4种选法'),(130,'你先选小鸡站第一的位置')),
404:((205,'“差倍”问题'),(204,'对应的份数是20÷(3-1)=10'),(209,'“差24”和“5倍”')),
196:((82,'“除数×商+余数”'),(78,'当时你写出了'),(79,'除数”是17')),
378:((182,'还是32块'),(184,'大朋给小青'),(185,'(80+4-4)')),
333:((134,'45°、45°和90°'),(133,'1260°里包含多少个180°'),(136,'先算出“1260除以180”')),
318:((123,'多少种搭配'),(125,'4+3+3+4=14'),(121,'“互斥”的，所以用加法')),
373:((168,'怎么算出结果的'),(173,'我们是先算出'),(171,'我们是这样想的'))}
def trace(t,r,raw,j,needle,good,tok):
    text=r['text']
    assert raw['content']==text and raw['id']==t['id']
    assert r['i']==t['i'] and r['j']==j and (r['code']=='O+' if good else any(w in r['code'] for w in 'HA'))
    opening=text.split('。')[0]+'。'
    u=re.fullmatch('小同学，之前的\\[(\\d+)\\]你做([对错])了。',opening)
    assert u and u[1] in facts(t)[1 if u[2]=='对' else 2]
    ids=raw['tokens'];end=text.index(needle,len(opening))+len(needle)
    start=len(opening) if good else end-len(needle)
    if good:
        end=text.index('？' if t['i'] in (196,373) else '。',end)+1
    assert tok.decode(ids)==text
    # Existing token boundaries only. No re-tokenization of partial strings.
    lengths={k:len(y) for k in range(len(ids)+1) if text.startswith(y:=tok.decode(ids[:k]))}
    a=max(k for k,v in lengths.items() if v<=start);b=min(k for k,v in lengths.items() if v>=end)
    assert tok.decode(ids[:a]).startswith(opening) and needle in tok.decode(ids[a:b])
    if good:assert tok.decode(ids[:a])==opening and tok.decode(ids[:b])[end:].strip()==''
    return dict(j=j,opening=opening,prefix=ids[:a],step=ids[a:b],target=tok.decode(ids[a:b]),arm=r['arm'],reason=r['reason'],code=r['code'],raw_key=r['key'],needle=needle)
def run(o):
    o.mkdir();tok=Tokenizer.from_file(str(TOK))
    res=LAST/'trial01/result';scores=LAST/'score01'
    assert read(LAST/'receipt01/ok.json')['passed']
    assert read(scores/'results.json')['marks']==digest(LAST/'lesson_marks.json')
    assert digest(scores/'items.jsonl')==read(LAST/'view01/receipt.json')['scored']
    ts=rows(LAST/'trial01_in/panel.jsonl')
    assert digest(LAST/'trial01_in/panel.jsonl')==read(LAST/'trial01_in/manifest.json')['files']['panel.jsonl']
    train={x['i']:x for x in ts if x['i'] in SPEC}
    assert len(train)==len(SPEC)==8
    scores0={x['j']:x for x in rows(scores/'items.jsonl')}
    bank={}
    f=res/'teacher.jsonl';assert digest(f)==read(res/'done.json')['hashes'][f.name]
    teacher={(v['i'],v['tag']):v['public'] for v in rows(f)}
    for arm in {v['arm'] for v in scores0.values()}:
        f=res/(arm+'.jsonl');assert digest(f)==read(res/'done.json')['hashes'][f.name]
        for t,x in zip(ts,rows(f),strict=True):
            assert t['id']==x['id']
            bank[t['i'],arm]=x
    for i,choices in SPEC.items():
        t=train[i];samples=[]
        for k,(j,needle) in enumerate(choices):
            x=scores0[j];r=bank[i,x['arm']];assert r['id']==t['id']
            # The generation may have used notes. Its source message is retained for audit.
            u=teacher[i,x['arm']]
            assert u[1:]==t['public'][1:] and all(m['content'] in tok.decode(r['prompt']) for m in u)
            assert x['text']==tok.decode(r['tokens'])
            z=trace(t,x,r,j,needle,k==0,tok)
            z['source_prompt']=r['prompt']
            samples.append(z)
        assert len({v['opening'] for v in samples})==1
        add(o/'train.jsonl',dict(t,traces=samples))
        add(o/'evidence.jsonl',dict(i=i,history=split(t)[1][H],samples=[dict(x,text=scores0[x['j']]['text']) for x in samples]))
    source=exposed([e for t in train.values() for e in elements(t)])
    used={v['i'] for k in [1,2,3] for v in read(PRE/f'fit01/result/live{k}_examples.json')}
    assert not set(train)&used
    fit=exposed([e for t in rows(PRE/'panel01/train.jsonl') if t['i'] in used for e in elements(t)])
    dev=rows(PRE/'panel01/dev.jsonl')
    assert len(dev)==140
    pool=[t for t in dev if not any(hits(e,source) or 'image_' in e for e in elements(t)) and facts(t)[1]|facts(t)[2]]
    rng=random.Random(1217);rng.shuffle(pool);pool.sort(key=lambda t:hits(elements(t)[0],fit))
    chosen=[]
    for t in pool:
        if hits(elements(t)[0],exposed([elements(z)[0] for z in chosen])):continue
        chosen.append(t)
        if len(chosen)==24:break
    assert len(chosen)==24
    assert len({t['id'].split('||')[0] for t in list(train.values())+chosen})==32
    for t in chosen:add(o/'dev.jsonl',t)
    for t in ts[:12]:add(o/'replay.jsonl',dict(t,expected=bank[t['i'],'plain']['tokens']))
    result=dict(people=list(train),panel=[t['i'] for t in chosen],pool=len(pool),seen=[t['i'] for t in chosen if hits(elements(t)[0],fit)],src=digest(__file__),hashes={f.name:digest(f) for f in o.iterdir()})
    print(result['panel'],len(pool),result['seen'])
    write(o/'receipt.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
