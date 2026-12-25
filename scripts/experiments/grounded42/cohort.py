"""Check exposures by identity, template and public historical question separately."""
from . import (R,J,G,SRC,inputs,rows,read,dump,sha,header,qid,card)
from ..education21.records import TABLE
from ..dk_joint42.history import archive

def oldq(h):
    return h.splitlines()[0].strip('[]')

def stamp(s):
    return s.split('时间: ')[-1].splitlines()[0]

def make():
    a,b,dev=inputs()
    d=G/'panel01/inputs'
    z=read(d/'manifest.json')['hashes']
    for k,v in z.items():assert sha(d/f'{k}.jsonl')==v
    pool=rows(d/'sft420.jsonl')
    neut=rows(d/'neutral420.jsonl')
    assert [v['id'] for v in pool]==[v['id'] for v in neut]==read(G/'uniform/config.json')['ids']
    assert all(x['public']==y['public'] for x,y in zip(pool,neut))
    index={v['id']:v for v in pool}
    assert all(x['content']==index[x['id']]['content'] for x in a)
    changes=[i for i,x in enumerate(a,1) if x['public']!=index[x['id']]['public']]
    table={x['question_id']:x['cluster'] for x in rows(TABLE)}
    p={}
    for k,src in (('pool',pool),('fit',b)):
        questions=set(map(qid,src))
        templates={table[t] for t in questions}
        history=[card(x)['可引用历史'] for x in src]
        no_time=[i for i,(v,ls) in enumerate(zip(src,history),1) if any(stamp(h)>=stamp(header(v)) for h in ls)]
        old={oldq(h) for g in history for h in g}
        out={table[t] for t in old}
        overlap=old&set(map(qid,dev))
        subset=lambda test:[i for i,x in enumerate(dev,1) if test(qid(x))]
        p[k]=dict(n=len(src),questions=len(questions),templates=len(templates),
            same_student=len(set(x['id'].split('|')[0] for x in src)&set(y['id'].split('|')[0] for y in dev)),
            same_q=subset(lambda q:q in questions),same_template=subset(lambda q:table[q] in templates),
            records=sum(map(len,history)),old_templates=len(out),old_q=len(old),old_dev_q=sorted(overlap),
            train_with_dev_q=[i for i,ls in enumerate(history,1) if any(oldq(h) in overlap for h in ls)],
            dev_in_card=subset(lambda q:q in old),dev_template_in_card=subset(lambda q:table[q] in out),
            self_q=[i for i,(x,ls) in enumerate(zip(src,history),1) if any(oldq(h)==qid(x) for h in ls)],
            no_time=no_time)
        assert not p[k]['same_student'] and not p[k]['same_q'] and p[k]['same_template']==[93,124]
    repeats=[i for i,x in enumerate(dev,1) if any(qid(x)==oldq(h) for h in card(x)['可引用历史'])]
    assert repeats==[46,136]
    for val in (True,False):
        for x,e in archive(val):
            assert not e['later']
            assert all(h in e['prior'] for h in card(x)['可引用历史'])
    assert not p['fit']['self_q'] and not p['fit']['no_time']
    assert len(p['fit']['dev_in_card'])==42 and len(p['pool']['dev_in_card'])==64
    return dict(groups=p,index='1-based row of actual frozen dev / fit array',dev_repeat=repeats,
                changed_from_pool=changes,source=z,template=sha(TABLE),legacy=sha(J/'state01/summary.json'),
                dev_sha=sha(J/'dev.jsonl'),fit_sha=sha(J/'b.jsonl'))

def check():
    data=make()
    path=R/'targets/exposure.json'
    if not path.exists():dump(path,data)
    assert read(path)==data
    return data
if __name__=='__main__':
    e=check()
    for k,x in e['groups'].items():
        print(k,{n:(len(v) if isinstance(v,list) else v) for n,v in x.items()})
    print('public changes',e['changed_from_pool'])
