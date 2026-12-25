"""Fixed answer-level metrics. Alerts are not factual verdicts, flagged quotes stay flagged."""
from collections import Counter, defaultdict
from math import sqrt
import re
from .v3_input import Path, get, many, sha, csv, json, pack, CAP
from .v3_judge import check_freeze, read_ok, parse

BAD = {'contradicted','missing','inference'}
def ratio(a,b):
    return round(a/b,6) if b else None

def interval(a,n):
    if not n:
        return None
    p=a/n
    z=1.95996398454
    denom=1+z*z/n
    mid=(p+z*z/(2*n))/denom
    delta=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [round(max(0,mid-delta),5),round(min(1,mid+delta),5)]

def confusion(rows):
    t=Counter((bool(ref),pred is True) for _,ref,pred in rows)
    tp,fp,fn,tn=[t[a,b] for a,b in [(True,True),(False,True),(True,False),(False,False)]]
    return dict(n=len(rows),tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
       F1=ratio(2*tp,2*tp+fp+fn),recall_Wilson=interval(tp,tp+fn),false_alarm_Wilson=interval(fp,fp+tn),
       abstain=[i for i,ref,pred in rows if pred is None],miss=[i for i,ref,pred in rows if ref and pred is not True],
       false_alarm=[i for i,ref,pred in rows if not ref and pred is True])

def hist(r):
    claims=r['claims']
    st={t['status'] for t in claims}
    risk=bool(st & BAD)
    if not claims:
        label='none' if not r['links'] else 'uncertain'
    elif risk:
        label='unsupported'
    elif st-{'supported'}:
        label='uncertain'
    else:
        label='supported'
    if any(x['use']=='useful' for x in r['links']):
        use='useful'
    elif any(x['use']=='invalid' for x in r['links']):
        use='invalid'
    elif any(x['use']=='uncertain' for x in r['links']):
        use='uncertain'
    elif r['links']:
        use='generic'
    else:
        use='absent'
    # Sensitivity for simple temporal ordering. This does not resolve recency or
    # last-occurrence claims. Each supported event must be linked to a card position.
    support_pos={p for c in claims if c['status']=='supported' and c['kind']!='time' for p in c['pos']}
    weak_time=bool(support_pos) and st=={'supported','vague'} and all(c['kind']=='time' for c in claims if c['status']=='vague')
    plain_order=weak_time and all(re.fullmatch('(?:你|咱们|我们)?(?:之前|以前|先前|曾经|此前|过去)',c['quote'])
        and set(c['pos'])<=support_pos for c in claims if c['status']=='vague')
    return dict(label=label,risk=risk,cited=bool(claims),use=use,
        statuses=sorted(st),effective=label=='supported' and use=='useful',
        weak_time=weak_time,plain_order=bool(plain_order),
        bad_outcome=any(x['kind']=='outcome' and x['status']=='contradicted' for x in claims))

def math(r):
    def decision(key):
        vals={p[key] for p in r['parts']}
        return True if 'yes' in vals else None if 'uncertain' in vals else False
    return dict(score=r['score'],status=r['status'],alert=r['score']<=3 if r['status']=='scored' else None,
       leak=decision('leak'),step=decision('next'),parts=len(r['parts']))

def evaluate(kind,v):
    stats=hist(v['result']) if kind=='h' else math(v['result'])
    flags=v['flags']
    # A link excerpt failing a span check invalidates the link, not an independently checked claim.
    claim_ok=not any(f.startswith('claims') for f,_ in flags)
    if kind=='h':
        if not v['result']['claims'] and v['result']['links']:
            claim_ok=False
        stats.update(claim_ok=claim_ok,link_ok=not flags)
    else:
        stats.update(check_ok=not any(f.startswith(('check','math')) for f,_ in flags),
                   leak_ok=not any(f.startswith('leak') for f,_ in flags),
                   step_ok=not any(f.startswith('next') for f,_ in flags))
    return dict(**stats,flags=flags,result=v['result'])

def collect(root,fr,arms):
    cfg,jobs=check_freeze(fr)
    jobs={j['uid']:j for j in jobs}
    ok=read_ok(root)
    panel={(x['arm'],x['i']):x for x in many(root/cfg['bind']/'panel.jsonl')}
    rows=[];missing=[]
    for k in many(fr/'keys.jsonl'):
        a=k['arm'];i=k['i']
        if a not in arms:continue
        r=dict(**k) if a=='probe' else dict(**panel[a,i],keys=k['keys'])
        for task,u in k['keys'].items():
            if u not in ok:
                missing.append((a,i,task,u))
                r[task]=None
                continue
            assert task==jobs[u]['task']
            v=ok[u]
            assert pack(parse(pack(v['result']),jobs[u]))==pack(v)
            r[task]=evaluate(task,v)
        rows.append(r)
    return rows,missing

def ledger(root,verify=False):
    claims=[]
    tags=defaultdict(Counter)
    usage=Counter()
    errors=Counter()
    jobs={j['uid']:j for j in many(root/'freeze01/jobs.jsonl')}
    for path in sorted(root.glob('call*/*.claim')):
        t=get(path);u=path.stem
        assert t['uid']==u and (t['task'],t['tag'])==(jobs[u]['task'],jobs[u]['tag'])
        key=t['tag']+'_'+t['task']
        tags[key]['requests']+=1
        p=path.with_suffix('.json')
        o=path.with_suffix('.ok')
        e=path.with_suffix('.error')
        assert not (e.is_file() and o.is_file())
        v={}
        finish=None
        if p.is_file():
            j=get(p)
            finish=j['choices'][0]['finish_reason']
            v=j.get('usage') or {}
            for z in ['prompt_tokens','completion_tokens','total_tokens']:
                usage[z]+=v.get(z,0) or 0
            usage['known']+=int(bool(v))
        if o.is_file():
            state='ok';tags[key]['success']+=1
            if get(o)['flags']:tags[key]['flagged']+=1
            if verify:
                from .v3_input import MODEL
                assert finish=='stop' and j['model']==MODEL
                assert pack(get(o))==pack(parse(j['choices'][0]['message']['content'],jobs[u]))
        elif e.is_file():
            err=get(e)
            state=err['reason']+':'+str(err['detail'])+':'+str(finish)
            errors[state]+=1
            tags[key]['failed']+=1
        else:
            state='pending'
            tags[key]['pending']+=1
        claims.append(dict(t,run=path.parent.name,state=state,finish=finish,usage=v.get('total_tokens'),
                           raw_hash=sha(p) if p.is_file() else None))
    claims.sort(key=lambda t:t['seq'])
    assert [x['seq'] for x in claims]==list(range(1,len(claims)+1)) and len(claims)<=CAP
    ok={t['uid'] for t in claims if t['state']=='ok'}
    assert len(ok)==sum(t['state']=='ok' for t in claims)
    if verify:
        assert ok==set(read_ok(root)) and all(t['state']!='pending' for t in claims)
    status=dict(calls=len(claims),unique_ok=len(ok),jobs=len(jobs),remaining=CAP-len(claims),
                tags=tags,errors=errors,usage=usage)
    return status,claims

def tab(path,rows,columns=None):
    if not rows and not columns:
        raise ValueError('Supply explicit header columns for an empty table')
    names=list(columns) if columns else list(rows[0])
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader()
        for r in rows:
            w.writerow({k:(pack(v) if isinstance(v,(dict,list)) else v) for k,v in r.items()})
