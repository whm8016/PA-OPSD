"""Supplemental analysis of the training pool, never used to pick a checkpoint."""
from .lessons import *
from collections import Counter,defaultdict
def run(out):
    out.mkdir()
    root=out.parent
    students={v['i']:v for v in rows(root/'panel01/train.jsonl')}
    srcs=['capture02','phase01','phase02']
    gens=[readout(root,n)[0] for n in srcs]
    final=rows(check(root/'phase03')/'live_train.jsonl')
    assert [v['id'] for v in final]==[v['id'] for v in students.values()]
    gens.append(dict(zip(students,final)))
    ks=[read(root/f'judgements{k}.json') for k in range(4)]
    ids=[int(i) for i in ks[0]]
    assert len(ids)==34 and all(set(t)==set(ks[0]) for t in ks)
    assert all(students[i]['role']!='confirm' for i in ids)
    summary=[];old=set()
    inputs=[]
    for k in range(4):
        if k<3:
            inputs.append([x['i'] for x in sum(read(root/f'phase0{k+1}_in/live.json'),[])])
        wrong=set();hist=set();math=set();uncertain=[]
        for i in ids:
            r=gens[k][i]
            t=students[i]
            assert r['prompt']==t['prompt'] and r['id']==t['id']
            code,why=ks[k][str(i)]
            assert truth(t,r['content'])
            if code in ('M','A','AM'):wrong.add(i)
            if 'M' in code:math.add(i)
            if 'A' in code:hist.add(i)
            if code not in ('M','A','AM','ok'):uncertain.append(i)
            add(out/'train.jsonl',dict(i=i,question=t['current'],steps=2*k,code=code,why=why,text=r['content']))
        prev=set(inputs[k-1]) if k else set()
        summary.append(dict(steps=2*k,error=len(wrong),math=len(math),attribution=len(hist),uncertain=uncertain,
            wrong=sorted(wrong),removed=sorted(old-wrong),added=sorted(wrong-old) if k else [],
            prior_selected_still_bad=sorted(prev&wrong),prior_selected_exited=sorted(prev-wrong)))
        old=wrong
    write(out/'counts.json',summary)
    for z in summary:print(z['steps'],z['error'],z['math'],z['attribution'],z['uncertain'],z['added'],z['prior_selected_still_bad'])
if __name__=='__main__':run(Path(sys.argv[1]))
