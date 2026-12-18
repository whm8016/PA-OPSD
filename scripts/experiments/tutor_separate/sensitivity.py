"""Descriptive cross checks only. All 36 stay in the original gate."""
from .score import *
from collections import Counter
def run(o):
    o.mkdir();b=o.parent
    a=read(b/'score01/results.json')
    xs=rows(b/'score01/items.jsonl')
    keep=rows(b/'overlap01/items.jsonl')
    assert len(keep)==36 and len(xs)==216
    by={(x['i'],x['arm']):x for x in xs}
    report={}
    for label,people in [('all',keep),('screen',keep[:24]),('confirm',keep[24:]),('unseen',[r for r in keep if r['unseen']]),('all_new',[r for r in keep if r['all_new']]),('no_repeat',[r for r in keep if not r['repeat']]),('pure_text',[r for r in keep if r['alltext']])]:
        ids=[r['i'] for r in people]
        metrics=summarize([x for x in xs if x['i'] in ids])
        if label in a['cells']:assert metrics==a['cells'][label]
        totals={k:sum(by[i,k]['code'] in ('O','O+') for i in ids) for k in ARMS}
        assert totals=={k:metrics[k]['ok'] for k in ARMS}
        delta={}
        for field in ('ok','use','history','math','assume','valid','missing'):
            op={k:sum(by[i,k][field] for i in ids) for k in ARMS}
            delta[field]=dict(old=(op['past']-op['both']+op['split']-op['now'])/(2*len(ids)),new=(op['now']-op['both']+op['split']-op['past'])/(2*len(ids)),interaction=(op['split']-op['past']-op['now']+op['both'])/len(ids))
        report[label]=dict(n=len(ids),arms=metrics,effects=delta)
        print(label,len(ids),list(totals.values()))
    assert a['eligible']==all(gate(report[label]['arms'],k)['passed'] for label,k in [('screen',3),('confirm',1)])
    for base in ['both','rule','plain']:
        for t in keep:
            i=t['i'];x,y=by[i,base],by[i,'split']
            add(o/'changes.jsonl',dict(i=i,base=base,before=x['code'],after=y['code'],change=int(y['ok'])-int(x['ok']),gain=[f for f in ['history','math','assume','missing'] if x[f] and not y[f]],new=[f for f in ['history','math','assume','missing'] if y[f] and not x[f]],texts_equal=x['text']==y['text']))
    write(o/'result.json',report)
if __name__=='__main__':run(Path(sys.argv[1]))
