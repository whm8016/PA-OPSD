"""Dev sensitivity only. Unchanged deployment. Reserve one slot for the last tied official record."""
import json,sys
from pathlib import Path
from .live_gpu import ROOT,sha,dump,rows
from ..study_cards.classifier_content import unpack
from ..diagnoser_evidence.evidence import fields

def probe(out):
    source=ROOT/'pool01/dev.jsonl'
    replay=ROOT/'deploy01/replay.jsonl'
    dump(out/'config.json',dict(source=sha(source),replay=sha(replay),script=sha(Path(__file__)),api=0))
    with (out/'blind.jsonl').open('x',encoding='utf8') as file:
        for x,y in zip(rows(source),rows(replay)[420:],strict=True):
            assert y['id']==x['sample_id']
            cur,h=unpack(x)
            f=fields(cur)
            assert len(h)==199
            pool=[fields(s) for s in h]
            prior=[pool[j-1]['qid'] for j in y['positions']]
            ties=[t['qid'] for t in pool if t['qid']!=f['qid'] and t['date']==f['date'] and t['result'] in ('正确','错误')]
            alt=prior if not ties or ties[-1] in prior else (prior[:3]+ties[-1:])
            assert len(alt)<=4
            print(json.dumps(dict(id=y['id'],strict=prior,probe=alt)),file=file)
    blind=rows(out/'blind.jsonl')
    ref=rows(ROOT/'coverage01/audit.jsonl')
    assert len(blind)==len(ref)==140
    result={}
    for arm in ('strict','probe'):
        hits=[]
        for x,y in zip(blind,ref):
            assert x['id']==y['id'] and set(x['strict'])==set(y['retain'])
            c=set(x[arm])
            a,b=set(y['prior']),set(y['tied'])
            hits.append(dict(id=x['id'],n=len(x[arm]),strict=len(c&a),tied=len(c&b),hit=len(c&(a|b)),
                 any=bool(c&(a|b)),all=bool(a|b) and a|b<=c,exact=bool(a|b) and a|b==c,changed=x[arm]!=x['strict']))
        result[arm]={k:sum(z[k] for z in hits) for k in hits[0] if k!='id'}
        dump(out/(arm+'.json'),hits)
    print(result);dump(out/'summary.json',result)
if __name__=='__main__':probe(Path(sys.argv[1]))
