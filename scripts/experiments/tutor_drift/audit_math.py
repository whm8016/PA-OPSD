"""Sensitivity to the old review, question grouping, and complete cluster removal."""
from pathlib import Path
import sys
from collections import Counter
from ..tutor_handoff.pack import rows,load,dump,digest,write
from ..tutor_replay.joint_eval import paired
from .panel import ARMS

def run(root,out):
    out.mkdir()
    d=root/'math01'
    rec=rows(d/'records.jsonl')
    prior=rows(d/'prior.jsonl')
    assert digest(root/'labels01/review.txt')==load(d/'results.json')['labels']
    old={x['j']:x['old'] for x in prior}
    changed={x['j'] for x in prior if x['old'][0]!=x['now'][0]}
    assert len(changed)==6
    base={x['j']:x for x in rec if x['arm']=='base'}
    assert len(base)==86 and len(rec)==430
    err={j for j in old if old[j][0]=='E'}
    assert len(err)==38
    cases=rows(root.parent/'tutor_replay_20261216_r1/input01/dev.jsonl')
    assert err==set(x['j'] for x in cases)
    results={};sens={}
    for arm in ARMS:
        r=[x for x in rec if x['arm']==arm]
        e=[x for x in r if x['j'] in err]
        results[arm]=dict(original38=dict(Counter(x['tag'] for x in e)),new48=dict(Counter(x['tag'] for x in r if x['j'] not in err)),
            no3816=dict(Counter(x['tag'] for x in r if x['q']!='3816')),size=len(r),unique=len(set(x['q'] for x in r)))
        if arm=='base':continue
        for name,before in [('current',{j:x['tag'] for j,x in base.items()}),('original',old)]:
            for metric,fn in [('error',lambda t:int(t[0]=='E')),('useful',lambda t:int(t=='P'))]:
                q=[x['q'] for x in r];delta=[fn(x['tag'])-fn(before[x['j']]) for x in r]
                keys=sorted(set(q));groups=[[s for k,s in zip(q,delta) if k==key] for key in keys]
                sens[arm+'-'+name+'-'+metric]=dict(people=paired(q,delta),question=paired(keys,[sum(g)/len(g) for g in groups]),
                  omit_one_range=[f((sum(delta)-sum(g))/(len(delta)-len(g)) for g in groups) for f in (min,max)])
    outliers=[dict(before=old[j],**base[j]) for j in base if old[j]!=base[j]['tag']]
    write(out/'disputed.jsonl',outliers)
    dump(out/'check.json',dict(entry=digest(Path(__file__)),source=digest(d/'results.json'),groups=results,
        sensitivity=sens,original_error=len(err),original_useful=sum(t=='P' for t in old.values())))
    print(results['live'],sens['live-original-useful'])
if __name__=='__main__':
    p=Path(sys.argv[1]);run(p,p/sys.argv[2])
