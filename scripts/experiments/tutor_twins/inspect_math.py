"""Combine locked anonymous researcher flags with the original DK judgements."""
from .panel import *
def run(o,report):
    b=o.parent;lock=read(b/'复核锁定.json')
    assert lock['source']==digest(b/'blind02/blind.jsonl')==digest(b/'blind01/blind.jsonl')
    bank={x['j']:x for x in rows(b/'blind02/blind.jsonl')}
    marks={int(i):code for i,code in lock['nonempty'].items()}
    assert marks.keys()<=bank.keys() and all(set(v)<=set('HMDP?') for v in marks.values())
    z=b/report
    assert read(z/'summary.json')['sha']==digest(z/'all.jsonl')
    o.mkdir()
    detail=rows(z/'all.jsonl')
    assert len(detail)==len(bank)==120 and {x['j'] for x in detail}==bank.keys()
    data={}
    for k in ARMS:
        vs=[x for x in detail if x['name']==k]
        assert len(vs)==24
        def flag(x):
            return marks.get(x['j'],'')
        def loss(x):
            return bool(set(flag(x))&set('HMD'))
        def joint(reject):
            return sum(all(x['target'] and not reject(x) for x in vs if x['anchor']==str(h)) for h,i,j in PAIRS)
        approved=[x['i'] for x in vs if loss(x) and x['ok']]
        for x in vs:
            assert x['i']==bank[x['j']]['i'] and x['text']==bank[x['j']]['text']
            add(o/'reviewed.jsonl',dict(**x,review=flag(x)))
        data[k]=dict(counts={s:sum(s in flag(x) for x in vs) for s in 'HMDP?'},
            any_risk=sum(map(loss,vs)),missed=approved,
            veto_ok=sum(x['ok'] and not loss(x) for x in vs),
            veto_target=sum(x['target'] and not loss(x) for x in vs),veto_both=joint(loss),
            strict_both=joint(lambda x:loss(x) or '?' in flag(x)))
        print(k,data[k])
    write(o/'summary.json',dict(sha=digest(o/'reviewed.jsonl'),lock=digest(b/'复核锁定.json'),arms=data))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
