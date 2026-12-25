"""Choose complete comparisons within the shared limit after matching all 1,120 records."""
from . import R,sha,read,dump,rows,lines,hidden
from .plan import SPECS,verify
from .prior import SECOND,PROOF,previous
import sys,datetime

PRIMARY=('raw','b0','b2','b3','b4','b6')
def choose(requests,by,available):
    # arrange() shuffles within a learner, so the original owner might be a
    # secondary arm even when a primary arm needs exactly the same score.
    keyset={j['key'] for k in PRIMARY for j in by[k] if j['key']}
    all_rows=[j for j in requests if j['key']]
    assert len({j['key'] for j in all_rows})==len(all_rows)
    main=[j for j in all_rows if j['key'] in keyset]
    def extra(n):
        return min(48,max(4,(n+19)//20)) if n else 0
    primary_only=len(all_rows)+extra(len(all_rows))>available
    todo=main if primary_only else all_rows
    assert len(todo)+extra(len(todo))<=available,'primary comparisons at risk, pause before requesting'
    return todo,dict(needed=len(all_rows),planned=len(todo),retries=extra(len(todo)),
        limit=len(todo)+extra(len(todo)),primary_missing=len(main),secondary_deferred=len(all_rows)-len(todo),
        primary_only=primary_only,arms=list(PRIMARY) if primary_only else list(SPECS))

def verify_pick(d,by,requests,b):
    assert R==SECOND and b['prior_receipt']==PROOF and b['ceiling']==1000 and not b['specific_consent']
    prev,ok=previous()
    assert b['prior_task_calls']==prev['calls'] and b['demo']==b['correction']==b['diagnosis']==0
    todo,test=choose(requests,by,1000-prev['calls'])
    assert all(b[k]==v for k,v in test.items())
    assert not {j['key'] for j in requests}&ok
    payload=R/b['freeze']/'requested.jsonl'
    assert sha(payload)==b['selected'] and [dict(slot=j['slot'],id=j['id'],key=j['key']) for j in todo]==rows(payload)
    for k in b['arms']:
        assert len(by[k])==140 and all(j['key'] for j in by[k])
    return todo

def seal(tag,dry,inventory):
    from .grading import validate,authorize
    hidden();verify()
    assert R==SECOND and not (R/'content_budget.json').exists() and not (R/'content').exists()
    d=R/dry;inv=R/inventory/'verified.json'
    v=read(inv)
    assert v['dry']==sha(d/'verified.json') and v['n']==1120 and v['api']==0 and v['potential_matches']==0
    assert v['file_check']==sha(inv.parent/'scan.json') and not read(inv.parent/'scan.json')['overlaps']
    _,_,by,requests,_=validate(d)
    prev,ok=previous()
    todo,test=choose(requests,by,1000-prev['calls'])
    assert v['needed']==test['needed'] and not {j['key'] for j in todo}&ok
    z=R/tag;z.mkdir()
    lines(z/'requested.jsonl',[dict(slot=j['slot'],id=j['id'],key=j['key']) for j in todo])
    b=dict(**test,plan=sha(R/'plan.json'),prior_receipt=PROOF,prior_task_calls=prev['calls'],ceiling=1000,
        time=datetime.datetime.now().astimezone().isoformat(),specific_consent=False,dry=sha(d/'verified.json'),
        freeze=tag,selected=sha(z/'requested.jsonl'),inventory=inventory,inventory_proof=sha(inv),
        demo=0,correction=0,diagnosis=0,training=0,api=0,source=sha(__file__),
        purpose='Only missing official Content for complete, predeclared comparisons, including any retries')
    assert verify_pick(d,by,requests,b)==todo
    dump(R/'content_budget.json',b)
    assert authorize(d)==b
    dump(z/'verified.json',dict(proof=sha(R/'content_budget.json'),api=0,prior=prev['calls'],limit=b['limit']))
    print(b)
if __name__=='__main__':seal(*sys.argv[1:])
