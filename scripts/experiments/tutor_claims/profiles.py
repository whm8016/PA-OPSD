"""Read both mean log probability and unnormalised log probability, never tune on dev."""
from pathlib import Path
import sys
from collections import defaultdict
from statistics import mean
from ..tutor_repair.task import rows,read,write,add
from ..tutor_repair.measure import interval

def one(r,scale):
    assert r['signs'][0]==r['signs'][3]==-r['signs'][1]==-r['signs'][2]
    n,m=[len(x) for x in r['suffix']] if scale=='total' else (1,1)
    x=[m*b-n*a for a,b in r['nll']]
    y=r['signs']
    v=[u*s for u,s in zip(x,y,strict=True)]
    return dict(ok=min(v)>0,individual=sum(d>0 for d in v),signed=sum(v)/4,
                positive=sum(s>0 for s in x),per_old=all(v[k]+v[k+2]>0 for k in [0,1]),
                per_student=all(v[k]+v[k+1]>0 for k in [0,2]),cell=v)
def both(a,b,scale):
    assert a['key']==b['key'] and a['signs']==b['signs']
    l,r=one(a,scale),one(b,scale)
    return dict(both=l['ok'] and r['ok'],first=l['ok'],reverse=r['ok'],cell=l['individual']+r['individual'],
        right=l['positive']+r['positive'],ordered=l['per_old'] and r['per_old'],
        linked=l['per_student'] and r['per_student'],direction=min(l['signed'],r['signed'])>0,
        interaction=(l['signed']+r['signed'])/2,margin_a=l['cell'],margin_t=r['cell'])

def stats(v):
    if not v:return None
    avg=defaultdict(list)
    for x in v:avg[x['qid']].append(x['both'])
    return dict(n=len(v),nq=len(avg),pair_macro=mean(mean(k) for k in avg.values()),
        **{k:sum(x[k] for x in v) for k in ['both','first','reverse','right','cell','ordered','linked','direction']},
        interaction=mean(x['interaction'] for x in v))

def run(o,stage,out):
    out.mkdir()
    verify=read(o/stage/'verified.json')
    assert verify['ok']
    label='admit' if stage.startswith('confirm') else 'dev' if stage.startswith('dev') else 'gate'
    src=o/stage/'result'
    group=read(o/'cross01/metadata.json')[label]
    names=['confirm'] if label=='admit' else ['start','ce','random','fixed','live']
    results={}
    for scale in ('mean','total'):
        table={}
        raw={}
        for name in names:
            t,r=[rows(src/(name+str(i)+'.jsonl')) for i in (0,1)]
            sub=[]
            for v,w,m in zip(t,r,group,strict=True):
                assert v['key']==w['key']==m['rank']
                x=dict(key=v['key'],qid=m['cur'],same_module=min(m['depth'])>=1,
                       clean=not m['tied'],**both(v,w,scale))
                sub.append(x)
                add(out/(scale+'_'+name+'.jsonl'),x)
            raw[name]=sub
            table[name]=dict(all=stats(sub),same_module=stats([a for a in sub if a['same_module']]),
                             strict=stats([a for a in sub if a['clean']]))
        if label!='admit':
            for name in names:
                if name=='live':continue
                comp=[int(x['both'])-int(y['both']) for x,y in zip(raw['live'],raw[name],strict=True)]
                table['live-'+name]=interval(comp,[x['cur'] for x in group])
        results[scale]=table
        for k in names:print(scale,k,table[k]['all'])
    write(out/'summary.json',results)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
