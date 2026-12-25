"""Join archived rankings on the same 140 dev histories. No new retrieval or fitting."""
from collections import Counter
import json
import sys
from .cardpool import D, Path, fields, rows, sha, read, lines, dump


def audit(out):
    base = D.parent
    early = base/'gold_evidence_first'
    run = early/'autodl_5090_28031/sft_base_restart/runs/memory_first'
    fit = base/'harness_choice_20261216_r1'
    paths = {
        'original':early/'inputs_v1/sft_memory_first.jsonl',
        'receipt':run/'run_receipt.json', 'summary':run/'training_summary.json',
        'panel':D/'pool01/public.jsonl', 'cases':D/'analysis01/cases.jsonl',
        'learned':fit/'blind.jsonl', 'weights':fit/'ranker.json',
        'features':base/'harness_public_20261216_r1/public.jsonl',
        'cross':base/'harness_cross_20261216_r1/main01/paired.jsonl',
        'released':base/'harness_release_20261216_r2/public.jsonl',
    }
    config = dict(files={k:[p.as_posix(),sha(p)] for k,p in paths.items()},
                  script=sha(Path(__file__)), api=0, gpu=0, fit=0, dev=140)
    dump(out/'config.json',config)
    assert read(paths['receipt'])['data_sha256']==sha(paths['original'])
    assert read(paths['summary'])['optimizer_steps']==105
    from ..study_cards.classifier_content import unpack
    panel = list(rows(paths['panel']))
    train = {r['sample_id']:unpack(r) for r in rows(paths['original'])}
    assert len(train)==420 and len(panel)==560
    assert all(train[r['id']]==(r['now'],r['past']) and len(r['past'])==199 for r in panel[:420])
    dev=panel[420:]
    assert len({r['id'] for r in dev})==140
    assert not {x.split('||')[0] for x in train} & {r['id'].split('||')[0] for r in dev}
    take=lambda k:{r['id']:r for r in rows(paths[k])}
    learned, released, cross, cases=map(take,('learned','released','cross','cases'))
    import numpy as np
    from ..study_cards.harness.learn import matrix
    features=take('features')
    weights=read(paths['weights'])['content']
    assert weights['n']==242 and len(weights['w'])==26
    totals={}
    paired=[]
    for r in dev:
        key=r['id']
        c=cases[key]
        assert c['split']=='dev' and c['raw']==cross[key]['reference']
        assert len(r['past'])==199 and c['i']==r['i']
        def prior(t):
            return fields(t)['date']<fields(r['now'])['date']
        def convert(pos):
            assert all(1<=p<=199 and prior(r['past'][p-1]) for p in pos)
            return [fields(r['past'][p-1])['qid'] for p in pos]
        choices={k:c['methods'][k]['ids'] for k in ('old','latest','bge','balanced','top4','append')}
        choices['learned3']=convert(learned[key]['ranks']['content'])
        candidates=features[key]
        score=matrix(candidates) @ np.array(weights['w'])
        replay=[candidates['pool'][j]['pos'] for j in np.argsort(-score,kind='stable')[:3]]
        assert replay==learned[key]['ranks']['content']
        choices['learned1']=choices['learned3'][:1]
        choices['bm25']=convert(learned[key]['ranks']['bm25'])
        choices['top3']=choices['top4'][:3]
        choices['harness']=convert(released[key]['positions'])
        assert choices['harness']==cross[key]['B']['visible']
        assert choices['old']==cross[key]['A']['visible']
        eligible={fields(t)['qid'] for t in r['past'] if prior(t)}
        gold=set(c['prior'])
        assert gold<=eligible and all(set(s)<=eligible for s in choices.values())
        paired.append(dict(id=key,i=c['i'],current=r['now'],raw=c['raw'],prior=c['prior'],
                           tied_only=c['tied_only'],choices=choices,history=r['past']))
        for method,items in choices.items():
            a=totals.setdefault(method,Counter())
            a.update(n=1,shown=len(items),empty=int(not items))
            if not gold:
                continue
            s=set(items)
            a.update(people=1,labels=len(gold),top1=int(bool(gold.intersection(items[:1]))),
                     hit=len(gold&s),any_hit=int(bool(gold&s)),all_hit=int(gold<=s),
                     exact=int(gold==s),extra=len(s-gold))
    for a in totals.values():
        assert (a['n'],a['people'],a['labels'])==(140,72,85)
    assert totals['old']['hit']==58 and totals['top4']['hit']==77
    lines(out/'manifest.jsonl',({'i':r['i'],'id':r['id']} for r in dev))
    lines(out/'pairs.jsonl',paired)
    dump(out/'summary.json',totals)
    print(json.dumps(totals,indent=1))


if __name__=='__main__':
    name=sys.argv[1]
    assert name.startswith('exact') and name[5:].isdigit()
    dest=D/name
    dest.mkdir(exist_ok=False)
    with (dest/'run.log').open('x',encoding='utf8') as log:
        import contextlib, traceback
        try:
            with contextlib.redirect_stdout(log):
                audit(dest)
        except Exception:
            traceback.print_exc(file=log)
            dump(dest/'status.json',dict(ok=False))
            raise
        dump(dest/'status.json',dict(ok=True,summary=sha(dest/'summary.json')))
