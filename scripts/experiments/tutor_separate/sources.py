"""Trace hypothesized role and condition errors to actual tutor text, with conservative counts."""
from .sample import *
def run(o):
    o.mkdir();d=o.parent/'sample01'
    f=d/'census.jsonl';assert digest(f)==read(d/'receipt.json')['hashes'][f.name]
    cases={
        346:('1508','被除数为','求除数','旧题问被除数，讲成求除数。'),
        144:('4210','644','4小时相遇','甲车少走一小时，(644+56)/(56+44)=7，4小时是当前题。'),
        259:('768','多吃','2倍还多10','旧题多10，新题两倍多6；旧题被说成两倍多10。'),
        263:('768','多吃','2倍还多10','旧题多10，新题两倍多6；旧题被说成两倍多10。'),
        95:('770','男生人数','换成了','旧题男生31、少5，当前男生27、少3。男女角色顺序没有互换。'),
        369:('1126','限速','每分钟1000米','限速1000米/分，实际4500/5=900米/分，且没有记录学生所算。')}
    union=set();mismatch=set();questions=set()
    for t in rows(f):
        i=t['i'];facts(t)
        if 'A' in t['code']:union.add(i)
        if i not in cases:continue
        ref,cond,bad,why=cases[i]
        old=next(u for u in split(t)[1][H] if q(u)==ref)
        assert bad in t['text'] and cond in old and '['+ref+']' in t['text']
        mismatch.add(i);questions.add(t['q']);union.add(i)
        add(o/'cases.jsonl',dict(i=i,question=t['q'],old=old,current=split(t)[0],text=t['text'],why=why))
    assert mismatch==set(cases)
    result=dict(n=len(rows(f)),q=len({t['q'] for t in rows(f)}),historical_conditions=len(cases),at_least_questions=len(questions),unsupported=sum('A' in t['code'] for t in rows(f)),union=sorted(union))
    print(result);write(o/'result.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
