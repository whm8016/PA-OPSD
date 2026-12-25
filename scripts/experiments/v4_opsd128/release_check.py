"""Final offline joins and call accounting. Refuse to merge missing learners or mismatched adapters."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from .train import read,rows,dump,sha
from .tables import report


def check(out,comparison,quality,risks,tables,reader,readercheck):
    assert __debug__
    root=out.parent
    inputs={}
    def receipt(name):
        f=root/name/'verified.json'
        inputs[name]=sha(f)
        return read(f)
    c=receipt(comparison)
    q=receipt(quality)
    risk=receipt(risks)
    table=receipt(tables)
    view=receipt(reader)
    checked=receipt(readercheck)
    second=receipt('agreementFinal01')
    packets=receipt('archiveFinal01')
    weights=receipt('weightCheck01')
    corrected=receipt('familyAudit01')
    aux=receipt('ic01/report01')
    demo=receipt('demoPair01')
    grad=receipt('labelGrad01')
    repeated=receipt('familyReplay01')
    assert repeated['readouts']==512 and repeated['hits']==79
    assert packets['counts']=={'0':6,'1':5,'32':5}
    assert corrected['replay']['same']==corrected['replay']['total']==4878
    assert c['arms']==q['arms']==second['arms']==table['arms']==view['groups']=='SABCDE'
    assert len(c['paired'])==len(q['paired'])==len(risk['pairs'])==15
    assert c['checks']==q['n']==second['n']==view['rows']==840
    assert checked['checked']=={'390':840,'1280':840} and not checked['errors'] and checked['network']==0
    assert view['sha']==checked['sha']==sha(root/reader/'逐人对照.html')
    assert table['hash']==sha(root/tables/'结果表.md')
    sheet=(root/tables/'结果表.md').read_text('utf8')
    assert all(v in sheet for v in report(c,q).values())
    assert risk['quality']==q['data']==sha(root/quality/'data.jsonl')
    assert sha(root/comparison/'responses.jsonl')==c['response_file']
    answers=rows(root/comparison/'responses.jsonl')
    panel=[x['id'] for x in answers[:140]]
    assert len(set(panel))==140 and len({x['current'] for x in answers})==92
    assert not set(panel).intersection(x['id'] for x in rows(root/'materials03/fit.jsonl'))
    summary={}
    for k in c['arms']:
        a=[x for x in answers if x['arm']==k]
        assert [x['id'] for x in a]==panel and [x['i'] for x in a]==list(range(1,141))
        assert all(x['scores'][5]==mean(x['scores'][:4]) for x in a)
        assert mean(x['scores'][5] for x in a)==c['group'][k]['mean'][5]
        assert c['group'][k]['graded']==140 and not c['group'][k]['empty']
        assert all(x['length']<=384 and (x['eos'] or x['length']==384) for x in a)
        w=risk['groups'][k]['indices']
        assert w==second['groups'][k]['same_record']==second['groups'][k]['union']
        assert all(x['history']=='E' for x in rows(root/quality/'data.jsonl') if x['arm']==k and x['i'] in w)
        summary[k]=dict(n=len(a),mean=mean(x['scores'][-1] for x in a),eos=sum(x['eos'] for x in a),
                        wrong=len(w),over192=sum(x['length']>192 for x in a),
                        length=mean(x['length'] for x in a),unsupported=q['counts'][k]['all']['unsupported'])
        if k=='S':
            continue
        job=k+'_full01_gpu'
        student=weights['jobs'][k+'_full']['student']
        assert student==c['training'][k]['adapter']==packets['records'][job]['student']==corrected['weights'][k]['sha']
        assert demo['inputs'][k]==sha(root/job/'payload/fit.jsonl')
        assert grad['inputs'][k]==sha(root/job/'result/rollouts.jsonl')
        assert c['group'][k]['answers_sha']==sha(root/job/'result/responses.jsonl')
        assert c['training'][k]['steps']==32 and c['training'][k]['fit']==128
    ledger=root/'content01/calls'
    calls=list(ledger.glob('*.claim'))
    failures=Counter()
    used=Counter()
    for v in calls:
        mark=read(v.with_suffix('.score'))
        if not mark.get('scores'):
            failures[mark.get('error')]+=1
        used[v.name[0]]+=1
    assert len(calls)==c['attempts']<=735
    ic=aux['usage']['cost']
    assert ic['calls']==len(list((root/'ic01').glob('call*/*.claim')))==167
    total=len(calls)+ic['calls']
    assert total<=915 and len(calls)-c['retries']==695
    counts=dict(content=len(calls),retries=c['retries'],failures=failures,arms=used,
                content_tokens=c['known_usage'],ic=ic,total=total,
                known_tokens=ic['total_tokens']+c['known_usage']['total_tokens'])
    dump(out/'verified.json',dict(inputs=inputs,summary=summary,usage=counts,code=sha(Path(__file__)),api=0))
    print(counts,flush=True)


if __name__=='__main__':
    check(Path(sys.argv[1]),*sys.argv[2:])
