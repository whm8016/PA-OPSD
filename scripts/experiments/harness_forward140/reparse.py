"""Check every credited score against its raw response without a network client."""
from .common import *
from .grade import historical
from ..opd_evolution_research import content_deck as deck
from types import SimpleNamespace as NS
from unittest.mock import patch
from collections import Counter
import sys

def parse(sc,row,cache,source):
    key=row['key'];x=row['result']
    if not x or x.get('scores') is None:return None
    slot=x['slot'];gold=row['gold'];pred=row['pred']
    request=deck.bind(sc,pred,gold)
    assert key==request==x['key']
    if not key:
        assert not pred
        w=sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),pred,gold)
        assert x['scores']==w[0]
        return {'reason':'official_empty'}
    if key not in cache:
        f=source
        if row.get('via') and not row['via'].startswith('calls/'):f=Path(row['via']).parent
        docs=sorted((f/'calls').glob(slot+'.*.score'))
        doc=next(q for q in docs if read(q)==x)
        raw=doc.with_suffix('.json');resp=read(raw)
        claim=read(doc.with_suffix('.claim'))
        assert claim['key']==key and resp['model']==claim['model']==deck.MODEL
        tracker=[]
        def create(**kw):
            tracker.append(deck.digest(kw['messages']))
            assert kw['model']==deck.MODEL and kw['temperature']==0 and kw['max_completion_tokens']==2500
            return json.loads(json.dumps(resp),object_hook=lambda o:NS(**o))
        local=NS(chat=NS(completions=NS(create=create)))
        with patch.object(sys.modules['openai_helper'],'_get_openai_client',lambda *a,**kw:local):
            scores,why,err=sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),pred,gold)
        assert tracker==[key] and not err
        assert x['scores']==scores and x['reason']==why
        cache[key]=dict(scores=scores,raw=str(raw),sha=sha(raw))
    assert cache[key]['scores']==x['scores']
    return cache[key]
def check(out,inputs):
    sc,refs=deck.source()
    gold={r['_key']:sc._norm_text(r['content']) for r in refs}
    cache={};allrows=[]
    dump(out/'config.json',dict(entry=sha(Path(__file__)),api=0,upstream=deck.UPSTREAM,grader=deck.GRADER,
           inputs={str(f):sha(f) for f in inputs}))
    for f in inputs:
        for row in rows(f):
            assert row['gold']==gold[row['id']]
            r=parse(sc,row,cache,f.parent)
            allrows.append(dict(id=row['id'],arm=row.get('arm','retain'),audit=r))
    save(out/'audit.jsonl',allrows)
    result=dict(total=len(allrows),valid=sum(bool(t['audit']) for t in allrows),unique_raw=len(cache),api=0)
    dump(out/'summary.json',result)
    print(result)
if __name__=='__main__':
    base=ROOT/'content01'
    check(Path(sys.argv[1]),[BASELINE/'results.jsonl',*sorted(base.glob('scores*.jsonl'))])
