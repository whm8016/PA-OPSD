"""Paired readouts. No parameter fitting and no change to the assigned weights."""
from pathlib import Path
import sys
from statistics import mean
from ..tutor_repair.task import rows,read,write
from ..tutor_repair.measure import interval

def choices(o):
    assert read(o/'fit01/verified.json')['ok']
    p=o/'fit01/result'
    chosen={}
    log=rows(p/'history.jsonl')
    if len(log)==11:log.append(read(o/'fit01/verified.json')['reconstructed_last_selection'])
    for row in log:
        chosen[row['arm'],row['k']]=row['items']
    result=[]
    for k in [1,2,3]:
        initial=rows(p/f'initial{k}.jsonl')
        now=initial if k==1 else rows(p/f'current{k}.jsonl')
        assert [t['key'] for t in now]==[t['key'] for t in initial]
        a,b=chosen['live',k],chosen['fixed',k]
        assert chosen['ce',k]==b
        hits={x['key']:x['hits'] for x in now}
        def describe(w):
            return dict(cells=sum(hits[g] for g in w),perfect=sum(hits[g]==4 for g in w),
                        margin=mean(r['m'] for r in now if r['key'] in w))
        result.append(dict(round=k,n=len(initial),initial=sum(t['hits']==4 for t in initial),
            current=sum(t['hits']==4 for t in now),overlap=len(set(a)&set(b)),
            order=sum(i==j for i,j in zip(a,b,strict=True)),live=describe(a),fixed=describe(b),
            random=describe(chosen['random',k])))
    return result

def pair(l,r):
    assert all(x['qid']==y['qid'] and x['key']==y['key'] for x,y in zip(l,r,strict=True))
    return interval([int(x['both'])-int(y['both']) for x,y in zip(l,r,strict=True)],[x['qid'] for x in l])

def run(o,src,out):
    out.mkdir()
    selection=choices(o)
    write(out/'choices.json',selection)
    print('rounds',[(x['overlap'],x['initial'],x['current']) for x in selection])
    for scale in ('mean','total'):
        data={k:rows(src/(scale+'_'+k+'.jsonl')) for k in ('start','ce','random','fixed','live')}
        effects={}
        for k,g in [('live','fixed'),('fixed','ce'),('live','random'),('live','ce'),('ce','start'),('fixed','random')]:
            key=k+'-'+g
            effects[key]=pair(data[k],data[g])
            if k=='live':assert effects[key]==read(src/'summary.json')[scale][key]
            if g in ('fixed','ce'):print(scale,key,effects[key])
        write(out/(scale+'.json'),effects)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
