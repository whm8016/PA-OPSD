from .score import *
from ..time_binding.pack import split,q,date,H
from ..harness.cross import unpack
from ..math_weight.chronology import data,src
def grounding(x,hist,text):
    cur,c,_=split(x)
    cid=q(cur)
    ids=mentioned(text)-{cid}
    first=status(x,text)['first']
    visible={q(z) for z in c[H]}-{cid}
    prior={q(z) for z in hist if date(z)<date(cur)}-{cid}
    tied={q(z) for z in hist if date(z)==date(cur)}-{cid}
    assert visible<=prior and all(date(t)<=date(cur) for t in hist)
    good=facts(x)[1]
    absent=ids-(prior|tied)
    return dict(numbers=sorted(ids),empty=not c[H],visible=bool(ids and ids<=visible),
                all_good=bool(ids and ids<=good),any_out=bool(ids-visible),absent=sorted(absent),
                tied_only=sorted((ids-prior)&tied),hidden=sorted((ids&prior)-visible),first=first,
                adjacent=bool(first in absent and abs(int(first)-int(cid))==1))
def run(out):
    out.mkdir()
    assert verify(BASE/'score01')['api']==0
    data.verify(src)
    dev=read(TB/'full_panel01/dev.jsonl')
    refs=read(src/'dev_references.jsonl');raw=read(src/data.DEV_PROMPTS)
    study=read(BASE/'score01/scored.jsonl')
    seen=set();cards={};orig=[]
    for j,(x,p,t) in enumerate(zip(dev,raw,refs,strict=True)):
        cur,hist=unpack(p)
        assert len(hist)==199 and cur==split(x)[0]
        assert t['sample_id']==x['id']==p['sample_id']
        assert all(u in hist and date(u)<date(cur) for u in split(x)[1][H])
        assert tuple(x['prompt']) not in seen
        seen.add(tuple(x['prompt']))
        cards[x['id']]=x,hist
        g=grounding(x,hist,t['target']['content'])
        orig.append(dict(**g,number=j+1,q=x['q'],prediction=x['prediction'],reference=t['target']['content']))
    for v in study:
        x,hist=cards[v['id']]
        obj=grounding(x,hist,v['text'])
        assert (v['role']=='number')==bool(obj['numbers'])
        assert obj['first']==v['first'] and orig[v['number']-1]['q']==v['q']
        v.update(**obj,absent_in_ref=sorted(set(obj['absent'])&set(orig[v['number']-1]['numbers'])))
    write(out/'replies.jsonl',study);write(out/'ref.jsonl',orig)
    res={}
    for name,sub in [('all',study),('empty',[t for t in study if t['empty']]),('ref',orig)]:
        stats={k:sum(bool(t[k]) for t in sub) for k in ('numbers','visible','all_good','absent','any_out','hidden','tied_only','adjacent')}
        stats.update(n=len(sub),affected=len({v['number'] for v in sub if v['absent']}),qs=len({v['q'] for v in sub if v['absent']}))
        if name!='ref':
            stats.update(roles=Counter(v['role'] for v in sub),also_in_ref=sum(bool(t['absent_in_ref']) for t in sub),
                history=Counter(str(v['score']['history_score']) if v['score'] else 'missing' for v in sub if v['absent']))
        res[name]=stats;print(name,stats)
    for possible in (False,True):
        for f in ('visible','all_good'):
            rows=[x for x in study if x['possible']==possible and (x['role']=='direct' or x[f])]
            obs,support=match(rows,'direct','number')
            val=clustered(obs)
            fit=fixed_effects(support,'direct')
            res[str(int(possible))+'_'+f]=dict(paired=val,adjusted=fit,obs=obs)
            print(possible,f,len(obs),[round(v[4],4) for v in val['bounds']] if val else 'NA')
    save(out/'summary.json',res)
    save(out/'done.json',dict(api=0,source=sha(BASE/'score01/done.json'),code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
