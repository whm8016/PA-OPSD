"""Count admissible reference citations using public histories. No role in selection."""
from .evidence import *
from ..classifier_content import unpack
from ...diagnoser_evidence.evidence import fields
def run(out):
    out.mkdir()
    assert digest(REF)==checked(BASE/'baseline01')['refs']
    data=REF.parents[2]/'gold_evidence_first/inputs_v1/dev_prompts.jsonl'
    total=Counter()
    for x,v in zip(rows(data),rows(REF),strict=True):
        assert x['sample_id']==v['id']
        cur,h=unpack(x)
        now=fields(cur)
        assert cur==v['current'] and len(h)==199
        eligible={}; counts=Counter(q(t) for t in h)
        for t in h:
            f=fields(t)
            if f['date']<now['date'] and f['qid']!=now['qid'] and counts[f['qid']]==1:
                eligible[f['qid']]=f['result']
        refs=set(v['refs'])
        assert refs<=eligible.keys()
        target={k for k in refs if eligible[k]=='正确'}
        cards=[]
        for name in ('A','B'):
            c=v[name]['records']
            assert all(s in h and fields(s)['date']<now['date'] for s in c)
            cards.append({q(s) for s in c}&target)
        a,b=cards
        vals=dict(n=1,ref=bool(refs),possible=bool(target),old=bool(a),new=bool(b),
            either=bool(a|b),both=bool(a and b),only_a=bool(a and not b),only_b=bool(b and not a),
            neither=bool(target and not(a|b)),incorrect_only=bool(refs and not target))
        total.update(vals)
        add(out/'coverage.jsonl',dict(id=v['id'],number=v['i'],q=v['qid'],eligible=sorted(target),a=sorted(a),b=sorted(b),**vals))
    assert total['n']==140 and total['old']==50
    print(total)
    write(out/'done.json',dict(code=digest(__file__),raw=digest(data),ref=digest(REF),totals=total,api=0,
          hashes={'coverage.jsonl':digest(out/'coverage.jsonl')}))
if __name__=='__main__':run(BASE/sys.argv[1])
