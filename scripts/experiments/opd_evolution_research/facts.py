"""Unmask only after the per-text arithmetic review is committed in a hash-bound file."""
from collections import Counter,defaultdict
from .common import *
from .score import paired
import re
KEYS=('ok','finished','correct','error','answer','uncertain','retract','capped','empty','false_reject','endorse_error')
def parse(path,info):
    header,*records=path.read_text('utf8').strip().splitlines()
    assert header==info['sha'],(header,info)
    labels={}
    for row in records:
        if not row.strip() or row.startswith('#'):continue
        off,*tags=row.split()
        for no,g in enumerate(tags,int(off)):
            tag,_,reason=g.partition('/')
            assert re.fullmatch(r'[COEBU](?:R|F|A)?L?',tag) and no not in labels,(no,tag)
            if tag[0] in 'EBU' or len(tag)>1:assert reason,(no,tag)
            assert 'R' not in tag or tag[0] in 'CB'
            labels[no]=(tag,reason)
    assert set(labels)==set(range(info['different'])),set(range(info['different']))-set(labels)
    return labels
def features(rec,tag):
    ok=tag=='C' or tag=='CR'
    if rec['empty']:assert tag=='O'
    if 'R' in tag or 'A' in tag:assert rec['k']=='e'
    if 'F' in tag:assert rec['k']=='p'
    return {k:int(v) for k,v in zip(KEYS,
          [ok,ok and rec['ended'],tag[0] in 'CB',tag[0] in 'EB','L' in tag,tag[0]=='U',
           'R' in tag,not rec['ended'],rec['empty'],'F' in tag,'A' in tag],strict=True)}
def report(z):
    weights=list(dict.fromkeys(x['label'] for x in z))
    conditions=sorted(set(x['arm'] for x in z))
    one=defaultdict(dict)
    for v in z:
        arm=v['arm'] if len(weights)==1 else v['label'] if len(conditions)==1 else v['label']+'_'+v['arm']
        row=one[(v['idx'],v['k'])]
        assert arm not in row
        row[arm]=v
    controls=sorted(next(iter(one.values())))
    assert all(sorted(v)==controls for v in one.values())
    summaries={}
    for a in controls:
        summaries[a]=dict(n=len(one),**{k:sum(v[a][k] for v in one.values()) for k in KEYS})
    diff={}
    for i,a in enumerate(controls):
        for b in controls[i+1:]:
            rows0=[dict(idx=t[a]['idx'],q=t[a]['q'],cluster=t[a]['cluster'],**{k:t[a][k]-t[b][k] for k in KEYS}) for t in one.values()]
            diff[a+'-'+b]=paired(rows0,KEYS)|dict(gain={k:sum(v[k]==1 for v in rows0) for k in KEYS},loss={k:sum(v[k]==-1 for v in rows0) for k in KEYS})
    return dict(totals=summaries,comparisons=diff)
def run(out,mask,table):
    f=DATA/(table+'.txt');info=read(use(mask,'info.json'))
    assert sha(use(mask,'samples.jsonl'))==info['sha']
    tags=parse(f,info)
    (out/'review.txt').write_bytes(f.read_bytes())
    key=rows(use(mask,'key.jsonl'))
    msgs={z:s for v in rows(use(mask,'samples.jsonl')) for z,s in v['answers'].items()}
    data=[]
    for x in key:
        label,why=tags[int(x['code'])]
        data.append(dict(x,**features(x,label),tag=label,why=why,text=msgs[x['code']]))
    assert len(data)==info['total']
    lines(out/'samples.jsonl',data)
    by={k:report([x for x in data if x['k']==k]) for k in sorted(set(z['k'] for z in data))}
    if len(by)>1:by['all']=report(data)
    write(out/'counts.json',by)
    write(out/'info.json',dict(mask=mask,table=table,sha=sha(f),api=0,steps=0,reviewer='Codex single-rater mathematical checks',source=info['stage']))
    for k,v in by.items():print(k,v['totals'])
