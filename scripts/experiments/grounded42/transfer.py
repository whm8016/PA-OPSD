"""Aggregate a no-update replay and decide whether to test a full experience transfer."""
import sys,re
from collections import Counter
import numpy as np
from . import R,SRC,read,rows,sha,dump,lines,fixture
from .adapt import E,CONDITIONS
from .compare import contrast
from .targets import freeze
from .probe import verify

PAIRS=(('math','clean'),('state','math'),('state','shuffled'),('checked','state'),('general','checked'),
       ('evolve','general'),('evolve','checked'),('evolve','state'))
def avg(ls):
    return float(np.mean(ls))

def measure(u,w):
    t=u['target']['lp']
    s=u['sample']['lp']
    g=w['good']
    f=w['bad']
    row=dict(target=avg(t),question=avg(t[g['start']:g['end']]),first8=avg(t[:8]),sample=avg(s),head=avg(s[:8]))
    if f:
        row.update(fault=avg(s[f['start']:f['end']]),first=s[f['start']],mass=float(np.exp(s[f['start']])))
    return row

def summary(records,key):
    fields=['target','question','first8','sample','head','fault','first','mass']
    vals={}
    for f in fields:
        ls=[x['arms'][key][f] for x in records if f in x['arms'][key]]
        vals[f]=dict(n=len(ls),mean=avg(ls) if ls else None)
    return vals

def contrasts(records):
    cmp={}
    for u,v in PAIRS:
        result={}
        for field in ('target','question','first8','sample','head','fault','first','mass'):
            sample=[x for x in records if field in x['arms'][u]]
            if not sample:continue
            qa=np.array([x['arms'][u][field] for x in sample])
            qb=np.array([x['arms'][v][field] for x in sample])
            q=[x['q'] for x in sample]
            result[field]=dict(n_q=len(set(q)),**contrast(qa,qb,q))
        cmp[u+'-'+v]=result
    return cmp

def decision(comps):
    c=comps['evolve-state']
    primary=c.get('fault')
    safe=primary is not None and primary['mean']<0
    preserve=c['question']['mean']>=-.03
    extra=comps['evolve-general'].get('fault')
    return dict(formal=bool(safe and preserve),lowers_original=bool(safe),keeps_question=bool(preserve),
        lowers_vs_general=bool(extra and extra['mean']<0),ci_below_general=bool(extra and extra['ci'][1]<0),
        question_delta=c['question']['mean'],fault_delta=primary['mean'] if primary else None)

def main(tag,folder):
    assert re.fullmatch('probe_fit[0-9]{2}',tag) and folder.isalnum()
    job=R/tag
    verify(job)
    out=R/folder
    out.mkdir()
    output=rows(job/'result/measurements.jsonl')
    locked=read(E/'locked.json')
    for f in ['probe','boundaries']:assert locked[f]==sha(E/(f+'.jsonl'))
    assert locked['setup']==sha(E/'setup.json') and sha(E/'conditions.jsonl')==read(E/'setup.json')['choices']
    records=[]
    for x,w,z in zip(output,rows(E/'boundaries.jsonl'),rows(E/'conditions.jsonl'),strict=True):
        assert x['id']==w['id']==z['id'] and x['i']==w['i']==z['i'] and w['q']==z['q']
        arms={k:measure(v,w) for k,v in x['conditions'].items()}
        if not z['different']:assert arms['state']==arms['shuffled']
        records.append(dict(i=w['i'],id=x['id'],q=z['q'],risk=w['risk'],shift=z['different'],route=z['reason'],
                            group=z['situation'],arms=arms))
    assert len(records)==128 and sum(x['shift'] for x in records)==101
    lines(out/'rows.jsonl',records)
    subsets={'all':records,'swap':[x for x in records if x['shift']]}
    for name in ('空','对','错'):subsets[name]=[x for x in records if x['group']==name]
    panels={k:dict(n=len(v),summary={c:summary(v,c) for c in CONDITIONS},pairs=contrasts(v)) for k,v in subsets.items()}
    crit=decision(panels['all']['pairs'])
    info=dict(decision=crit,verified=sha(job/'verified.json'),panel=panels,source=sha(out/'rows.jsonl'),
        script=sha(SRC/'transfer.py'),program=sha(SRC/'probe.py'),markers=dict(Counter(x['risk'] for x in records)),
        prereq=sha(E/'locked.json'),parent=read(job/'verified.json')['parent'])
    dump(out/'stats.json',info)
    for k,v in panels['all']['pairs'].items():
        print(k,[(field,round(v[field]['mean'],5)) for field in ['fault','first','target','question'] if field in v])
    print('gate',crit)
    if crit['formal']:
        z=fixture('state')
        tasks=rows(E/'conditions.jsonl')
        updated=[dict(x,teacher=y['prompts']['evolve']) for x,y in zip(z,tasks,strict=True)]
        assert all(x['id']==y['id'] and y['prompts']['state']==x['teacher'] and x['teacher']!=u['teacher']
               for x,y,u in zip(z,tasks,updated,strict=True))
        freeze('evolve',updated,dict(changed=128,same_ce=128,parent=sha(R/'targets/state.jsonl'),
                   checked=sha(out/'stats.json'),proof=sha(E/'locked.json'),measured=tag,feedback=sha(E/'conditions.jsonl')))
    return info
if __name__=='__main__':main(*sys.argv[1:])
