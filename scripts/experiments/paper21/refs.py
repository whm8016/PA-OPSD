"""Separate bracket-only reference audit from broader explicit-number patterns."""
import re
from ..tutor_readout20.history import REF,scope
from ..tutor_readout20 import OFFICIAL,PINS
from ..dk_teacher128 import qid
from . import R,P,sha,rows
WIDE=re.compile(r'(?:编号|题号|题目编号)\s*[为是:：#]?\s*([0-9]{3,8})(?![0-9到至～~])|第\s*([0-9]{3,8})\s*(?:号|道|小)?题|(?<![0-9.])([0-9]{3,8})\s*号题')
def refs(text,current):
    classic=[s for s in REF.findall(text) if s!=current]
    named=[next(v for v in x if v) for x in WIDE.findall(text)]
    return classic,[v for v in named if v!=current]
def expand(dev,replies):
    assert sha(OFFICIAL)==PINS[OFFICIAL]
    out=[]
    for i,(x,z,u) in enumerate(zip(dev,replies,rows(OFFICIAL),strict=True)):
        assert z['id']==x['id']==u['_key']
        vis={t.splitlines()[0][1:-1] for t in scope(x,u)['visible']}
        all_ids={t.splitlines()[0][1:-1] for t in u['history_info']}
        a,b=refs(z['text'],qid(x))
        assert bool(a)==z['flags']['has_ref']
        out.append(dict(index=i+1,brackets=a,words=b,explicit=bool(a or b),
            external=sorted(set(a+b)-vis),missing=sorted(set(a+b)-all_ids)))
    return out
