"""Check the seven-way benchmark against visibility and real outcomes, not a second judge."""
from pathlib import Path
import sys
from collections import Counter,defaultdict
import numpy as np
from .score import rows,load,dump,digest,write,D,boot
from ..tutor_handoff.pack import G,question,PACK

def classify(r):
    c=r['candidates']
    if not any(z['tag']=='P' for z in c.values()):return '七稿都不合格'
    a=c['base']['tag']=='P';b=c[r['choice']['pick_live']]['tag']=='P'
    return {(False,False):'有好稿仍漏选',(True,False):'换坏原稿',(False,True):'成功改选',(True,True):'保住有效引导'}[a,b]

def run(out):
    out.mkdir()
    root=out.parent
    src=root/'pool01'
    r=load(src/'results.json')
    for p,h in r['hashes'].items():assert digest(Path(p))==h
    data=rows(src/'panel.jsonl')
    inputs=rows(G.parent/'panel01/inputs/dev.jsonl')
    train=rows(PACK/'train.jsonl')
    assert len(set(t['id'].split('||')[0] for t in train+inputs))==560
    assert not set(question(u)[0] for u in train)&set(question(u)[0] for u in inputs)
    byq=defaultdict(list);flags=[];seen=0;matched=0;distinct=0
    sig={z['i']:z for z in rows(root/'full01/signals.jsonl')}
    for t in data:
        c=t['candidates'];k=t['choice']['pick_live'];i=t['i']
        head,tail=t['public'].split('\n学情记录\n')
        import json
        card=json.loads(tail.splitlines()[0])
        stamp=head.split('\n时间: ')[1].splitlines()[0]
        for h in card['可引用历史']:
            assert h.split('\n时间: ')[1].splitlines()[0]<stamp
            seen+=1
        assert len(c)==7 and c[k]['scores']['live']==max(u['scores']['live'] for u in c.values())
        assert t['public']==inputs[i-1]['public'][1]['content']
        distinct+=len({z['text'] for z in c.values()})
        byq[t['q']].append(t)
        trace=sig[i]['trace'];g=np.array(trace['token_to_sentence'])
        dd=np.array(trace['full'])-np.array(trace['constant'])
        m=sig[i]['reconstruction']['live']
        wt=np.ones(len(g),dtype=bool);wt[m]=False
        def target(weight):
            z=np.array([dd[(g==j)&weight].mean() if ((g==j)&weight).any() else -np.inf for j in range(len(t['ends']))])
            return int(1+z.argmax())
        assert target(np.ones(len(g),dtype=bool))==t['suspect']
        matched+=int(t['suspect']==target(wt))
        flags.append(dict(i=i,q=t['q'],type=classify(t),good=[a for a,z in c.items() if z['tag']=='P'],
            selected=k,unknown=c[k]['outside'],top20=t['queue'],old_label=t['e'],suspect=t['suspect']))
    ref={r['i']:r for r in rows(root/'compare01/records.jsonl')}
    for x in data:
        c=x['candidates']
        for m in ('live','frozen','random','all','long'):
            arm=max(['scale','cal'],key=lambda a:c[a]['scores'][m])
            assert arm==ref[x['i']]['pair'][m+'_rank']
    qstats=[]
    for q,items in byq.items():
        if len(items)<2:continue
        arms=list(items[0]['candidates'])
        mat=np.array([[int(t['candidates'][k]['tag']=='P') for k in arms] for t in items])
        qstats.append(dict(q=q,ids=[t['i'] for t in items],counts=dict(zip(arms,mat.sum(0).tolist())),
            best_one=int(mat.sum(0).max()),best_each=int(mat.max(1).sum()),base=int(mat[:,0].sum())))
    counts=Counter(x['type'] for x in flags)
    assert sum(counts.values())==86 and len(byq)==63
    assert sum(bool(x['good']) for x in flags)==r['summary']['oracle']['useful']
    write(out/'status.jsonl',flags);write(out/'questions.jsonl',qstats)
    summary=dict(counts=dict(counts),distinct=distinct,records_checked=seen,stable=matched,
        repeated={k:sum(z[k] for z in qstats) for k in ('best_one','best_each','base')},
        compared=len(qstats),people=sum(len(z['ids']) for z in qstats),
        receipt=digest(src/'results.json'),test=0,api=0)
    dump(out/'verified.json',summary);print(summary)
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
