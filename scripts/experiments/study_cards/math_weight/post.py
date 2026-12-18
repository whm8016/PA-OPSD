"""Descriptive decomposition on unchanged replies. Never used for tuning or scoring."""
from .pack import *
from ..harness.cross_scores import stat,vector,KEYS
from .mechanism import stats
import numpy as np
def run(out,folder):
    out.mkdir()
    source=BASE/folder;assert load(source/'recheck.json')['parser']['confirmed']==270
    rows=read(source/'paired.jsonl');cases=read(BASE/'mechanism01/free.jsonl')
    metrics=read(BASE/'freecheck01/paired.jsonl')
    verify(BASE/'freeaudit01')
    assert len(rows)==len(cases)==140 and len(metrics)==86
    report={}
    for a,b in [('math','parent'),('equal','parent'),('math','equal')]:
        key=lambda name:'uniform' if name=='parent' else name
        coef={key(a):1,key(b):-1}
        sets={};gap=[]
        for s,t in zip(rows,cases,strict=True):
            assert s['id']==t['id'] and s['qid']==t['q']
            groups=['all']
            if t[a]['refs']==t[b]['refs']:groups.append('same_refs')
            if t[b]['hit'] and t[a]['hit']:groups.append('both_hit')
            elif t[b]['hit'] and t[a]['silent']:groups.append('loss_to_absent')
            else:groups.append('other')
            if not (t[b]['hit'] and t[a]['silent']):groups.append('excluding_loss_to_absent')
            m=next((x for x in metrics if x['id']==t['id']),None)
            if m:
                groups.append('text')
                d=m[a]-m[b]
                gap.append((d,t['q']))
                groups.append('higher_math' if d>0 else 'lower_math' if d<0 else 'tied_math')
            else:groups.append('image')
            for g in groups:sets.setdefault(g,[]).append(s)
        assert len(sets['text'])==86 and len(sets['image'])==54
        res={k:stat(v,coef) for k,v in sets.items()}
        res['raw_math']=stats(*zip(*gap))
        report[a+'_'+b]=res
        for name in ('text','image','same_refs','both_hit','loss_to_absent','excluding_loss_to_absent','higher_math','lower_math'):
            if name not in res:continue
            y=res[name]
            print(a,b,name,y['n'],[round(v[4],4) for v in y['bounds']],[round(v[4],4) for v in y['ci']])
    save(out/'stats.json',dict(contrasts=report,score=sha(source/'paired.jsonl'),math=sha(BASE/'freecheck01/paired.jsonl'),api=0,entry=sha(Path(__file__))))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
