"""Independently score raw bracket strings. Check the effects of template matching and batching."""
from .pack import *
from .compare import ARMS,verify
import re
def first(x,text):
    cur,c,_=split(x)
    ids=[n for n in re.findall(r'\[([0-9]+)\]',text) if n!=q(cur)]
    cited=ids[0] if ids else None
    visible=[u for u in c[H] if q(u)==cited]
    hit=bool(visible) and all(t.endswith('结果: 正确') for t in visible)
    return cited,hit

def run(out,src):
    out.mkdir();verify(src)
    a=read(src/'dev.jsonl');b=read(src/'paired.jsonl')
    cards=read(BASE/'panel01/dev.jsonl')
    assert len(a)==140 and len(b)==26
    train=read(BASE/'panel01/train.jsonl')
    targets={x['options'][0]['right'] for x in train}
    seen={q(t) for x in train for t in split(x['options'][0])[1][H]}
    summary={}
    for arm in ARMS:
        from collections import Counter
        z=Counter()
        for row,card in zip(a,cards,strict=True):
            v=row[arm]
            assert first(card,v['text'])==(v['first'],v['hit'])
            if v['hit'] and '刚才' in v['text'] and v['gap']>=86400:z['stale_anywhere']+=1
        for row in b:
            if not row['strict']:continue
            x=cards[row['number']-1]
            assert row['id']==x['id'] and row['right'] not in targets
            if row['right'] in seen:z['seen_in_card']+=1
            times=[];citations=[];wide=[];different=[]
            for k in ['original','mirror']:
                u=row[arm][k]
                near,far=u['near'],u['far']
                hits=[first(x,v['text'])[0]==row['right'] for v in (near,far)]
                assert all(hits)==u['cited']
                assert (near['text'].startswith('小同学，刚才') and not far['text'].startswith('小同学，刚才'))==u['time']
                times.append(u['time']);citations.append(u['cited'])
                wide.append(all(hits) and '刚才' in near['text'] and '刚才' not in far['text'])
                different.append(all(hits) and near['opened'] and far['neutral'])
            z['strict']+=1
            z['all_four_refs']+=int(all(citations))
            z['just_anywhere']+=int(all(wide))
            z['explicit_both']+=int(all(different))
            z['pass']+=int(all(times) and all(citations))
            z['same_batch_text']+=int(row[arm]['batch_match'])
            assert (all(times) and all(citations))==row[arm]['passed']
        assert z['strict']==12 and z['pass']==load(src/'summary.json')['strict']['passed'][arm]
        summary[arm]=dict(z)
    save(out/'summary.json',summary);print(summary)
    save(out/'done.json',dict(source=sha(src/'done.json'),entry=sha(Path(__file__)),hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],BASE/sys.argv[2])
