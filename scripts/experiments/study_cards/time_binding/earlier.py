from .compare import *
from ..lesson_rank.pack import FOLDERS
from ...tutor_repair.task import REF
from collections import Counter

def run(out,src):
    out.mkdir()
    verify(src)
    cards=read(BASE/'panel01/dev.jsonl')
    responses=FOLDERS[0]/'generate/responses.jsonl'
    assert sha(responses)==load(BASE/'probe_panel01/manifest.json')['models']['uniform']['raw']
    raw=read(responses)
    short=read(PREV/'probe01/result/uniform_free_original.jsonl')
    results=[];totals={a:Counter() for a in ARMS[1:]}
    for t,r,s,x in zip(cards,raw,short,read(src/'dev.jsonl'),strict=True):
        assert t['id']==r['id']==s['id']==x['id'] and r['prompt']==s['prompt']==t['prompt']
        assert r['tokens'][:16]==s['tokens']
        cur,card,_=split(t)
        full=status(t,r['content'])
        early=x['uniform']['hit']
        if early:assert full['hit']
        category='early' if early else 'later' if full['hit'] else 'miss'
        entry=dict(number=x['number'],q=x['q'],old=category,old_first=full['first'],old_text=r['content'])
        for arm in ARMS[1:]:
            v=x[arm];tot=totals[arm]
            tot[category]+=1
            if v['hit']:tot[category+'_now_hit']+=1
            if full['hit'] and not v['hit']:tot['lost_at_16']+=1
            if v['hit'] and v['first']==q(card[H][0]):tot['hit_first_position']+=1
            if v['first'] and card[H] and v['first']==q(card[H][0]):tot['copy_first']+=1
            entry[arm]=dict(hit=v['hit'],first=v['first'],text=v['text'])
        results.append(entry)
    write(out/'comparison.jsonl',results)
    print(totals)
    save(out/'totals.json',totals)
    save(out/'done.json',dict(source=sha(src/'done.json'),raw=sha(responses),entry=sha(Path(__file__)),hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],BASE/sys.argv[2])
