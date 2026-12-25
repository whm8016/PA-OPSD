"""Worst-case impact of a shared judgement flip, without modifying any review."""
from collections import Counter,defaultdict
from fractions import Fraction
from .common import *
PLAN='判定敏感性约定.md'

def bound(original,effects):
    change=0;ranking=[]
    for key,value in sorted(effects.items(),key=lambda p:(-abs(p[1]),p[0])):
        if value*original>=0:continue
        change+=value
        ranking.append(dict(key=key,impact=float(value),result=float(original+change)))
    n=next((i+1 for i,v in enumerate(ranking) if v['result']*float(original)<=0),None)
    if not original:n=0
    return dict(n=n,worst=float(original+change),modifiable=sum(x!=0 for x in effects.values()),
                rank=ranking,one=ranking[0]['result'] if ranking else float(original))

def outcome(x,metric,claim,math_label):
    if metric=='unsupported':return claim
    if metric=='error':
        assert not x['image']
        return int(math_label)
    assert not x['image'] and metric in ('joint','finished')
    return int(x['ended'] and not x['empty'] and math_label and (metric=='finished' or not claim))

def audit(data,metric):
    unique={x['idx']:(x['q'],x['cluster']) for _,x in data}
    per=Counter(unique.values());cluster=Counter(q[1] for q in per)
    labels={};changes=defaultdict(Counter);sums=Counter();weights=Counter();hits=Counter()
    for sign,x in data:
        key=(x['q'],x['cluster']);assert unique[x['idx']]==key
        w=Fraction(sign,2*len(per)*per[key]);weights[x['idx']]+=sign
        a=x['unsupported']
        m=x['tag'][0] in 'BE' if metric=='error' else x['tag']=='C'
        pred=outcome(x,metric,a,m)
        assert pred==x['actual_joint' if metric=='joint' else metric],(metric,x['tag'])
        sums[key]+=pred*w
        for which,val,other,u in [('claims',a,outcome(x,metric,1-a,m),x['contents']),
              ('math',m,outcome(x,metric,a,not m),x['q']+'\n'+x['contents'])]:
            if which=='math' and metric=='unsupported' or which=='claims' and metric in ('finished','error'):continue
            h=hashstr(u)
            assert labels.setdefault((which,h),val)==val
            changes[which][h]+=w*(other-pred);hits[which,h]+=1
    assert all(not v for v in weights.values())
    original=sum(sums.values())
    drop=[float((original-sum(v for q,v in sums.items() if q[1]==k))*len(per)/(len(per)-n)) for k,n in cluster.items()]
    results={}
    for which,local in changes.items():
        x=bound(original,local)
        for k in x['rank']:k['appearances']=hits[which,k['key']]
        results[which]=x
    return dict(people=len(unique),questions=len(per),clusters=len(cluster),difference=float(original),labels=results,
                 min_excluding_cluster=min(drop),max_excluding_cluster=max(drop))

def run(out,claims,source):
    info=read(use(source,'info.json'));assert info['source']==claims
    ref=read(use(source,'effects.json'))
    docs={(x['variant'],x['idx']):x for x in rows(use(claims,'samples.jsonl')) if x['field'] in ('H','J')}
    results=[];case=[]
    arms=['live-fixed','lesson-neutral','lesson-live','lesson-continue','fixed-ce','live-nlive','fixed-nfixed','nlive-nfixed']
    for field in ('H','J'):
        for d in arms+['note_interaction']:
            label=d+'@'+field
            if label not in ref:continue
            z=d.split('-') if d!='note_interaction' else ['live','nlive','nfixed','fixed']
            pair=[(1 if j%2==0 else -1,docs[m+'_'+s+'@'+field,i])
                  for s in ('42','314') for i in range(140) for j,m in enumerate(z)]
            for split in ['all','text','fresh']:
                group=[(a,x) for a,x in pair if split=='all' or not x['image'] and (split=='text' or not x['old_overlap'])]
                for k in (['unsupported'] if split=='all' else ['joint','finished','error']):
                    u=audit(group,k);r=ref[label][split]
                    assert abs(u['difference']-r['mean'][k])<1.e-12 and u['questions']==r['questions']
                    for q,v in u['labels'].items():
                        samples=v.pop('rank')
                        case.extend(dict(contrast=label,cohort=split,outcome=k,kind=q,rank=l+1,**t) for l,t in enumerate(samples))
                    results.append(dict(contrast=label,cohort=split,outcome=k,**u))
                    if label in ('live-fixed@H','lesson-neutral@J'):
                        print(label,split,k,round(u['difference'],4),[v['n'] for v in u['labels'].values()])
    lines(out/'samples.jsonl',results);lines(out/'keys.jsonl',case)
    write(out/'info.json',dict(plan=sha(ROOT/PLAN),claims=claims,paired=source,api=0,steps=0,n=len(results)))
