"""Post-hoc scope audit on existing rated replies, excluding the five pilot arms."""
import sys,re
from pathlib import Path
from collections import defaultdict,Counter
from ..tutor_repair.task import rows,write,read,add,digest,H,q,split,date
from .replay import SRC,ts,unpack
from .claims import OLD
SEP=re.compile(r'[。！？\n；;!?]')
JOIN=re.compile(r'\s*(?:题|那题|这题)?\s*(?:和|以及|与|、|还有|及|，)\s*第?\s*')
NUMBER=re.compile(r'\[(\d+)\]')
def markers(body,ages):
    events=[]
    for m in re.finditer('刚才',body):
        rest=SEP.split(body[m.end():],1)[0].split('刚才')[0]
        refs=[]
        linked=True
        end=None
        for j,r in enumerate(NUMBER.finditer(rest)):
            if j:linked=linked and bool(JOIN.fullmatch(rest[end:r.start()]))
            refs.append(dict(k=r[1],age=ages.get(r[1]),linked=linked))
            end=r.end()
        events.append(dict(at=m.start(),refs=refs,fragment=body[max(0,m.start()-12):m.end()]+rest[:83]))
    return events
def repair(body,ages,rule):
    changed=[]
    for e in markers(body,ages):
        v=e['refs']
        if rule=='first':v=v[:1]
        elif rule=='joined':v=[r for r in v if r['linked']]
        if rule=='all' or (rule!='none' and any(r['age'] is not None and r['age']>24 for r in v)):changed.append(e['at'])
    out=body
    for i in reversed(changed):out=out[:i]+'之前'+out[i+2:]
    assert re.findall(r'\d+',body)==re.findall(r'\d+',out) and len(body)==len(out)
    return out,changed
def ages_from_card(card):
    cur,h,_=split(card)
    visible=h[H]
    cnt=Counter(q(t) for t in visible)
    return {q(t):(ts(date(cur))-ts(date(t)))/3600 for t in visible if cnt[q(t)]==1 and q(t)!=q(cur) and date(t)<date(cur)}
def run(out):
    out.mkdir()
    samples=rows(OLD/'free01/responses.jsonl')
    skip={(x['id'],x[k]['text']) for x in samples for k in ('start','live','fixed','ce','random')}
    path=OLD/'archive01/responses.jsonl'
    responses=rows(path)
    assert len({(x['id'],x['text']) for x in responses})==len(responses)==2766
    cards=rows(OLD/'cross01/original.jsonl')
    raw=rows(SRC/'dev_prompts.jsonl')
    times={}
    for c,r in zip(cards,raw,strict=True):
        cur,h=unpack(r)
        assert c['id']==r['sample_id'] and cur==split(c)[0] and len(h)==199
        count=Counter(q(e) for e in h)
        # Runtime eligibility uses only the public card. Independent audit checks the full history.
        age=ages_from_card(c)
        past={q(t):(ts(date(cur))-ts(date(t)))/3600 for t in h if count[q(t)]==1 and date(t)<date(cur)}
        times[c['id']]=(age,{k:v for k,v in past.items() if k in age})
    arms=['none','all','first','joined','sentence']
    stats={k:Counter() for k in arms}
    rated=Counter()
    missed=set()
    cases=[]
    for x in responses:
        s=x['text']
        if (x['id'],s) in skip:continue
        age,full=times[x['id']]
        y=next((t['score'] for t in x['sources'] if t['score']),None)
        score=y['content_scores']['history_score'] if y else None
        events=markers(s,full)
        rec=dict(row=x['row'],i=x['i'],qid=x['qid'],body=s,history_original=score,events=events,arms={})
        for k in arms:
            body,changed=repair(s,age,k)
            remaining=[r['age'] for e in events if e['at'] not in changed for r in e['refs'] if r['age'] is not None]
            metric=dict(n=1,edited=int(bool(changed)),with_word=int('刚才' in body),nwords=body.count('刚才'),
                        remote=int(any(v>24 for v in remaining)),far=int(any(v>168 for v in remaining)),
                        near=int(any(v<=1 for v in remaining)),near_refs=sum(v<=1 for v in remaining))
            rec['arms'][k]=dict(text=body,changed=changed,metric=metric)
            stats[k].update(metric)
        if rec['arms']['none']['metric']['far']:
            missed.add(x['i'])
            rated.update(n=1,with_score=int(score is not None),high=int(score is not None and score>=4))
            if score is not None and score>=4:add(out/'high.jsonl',dict(row=x['row'],i=x['i'],events=events,original=y))
        if rec['arms']['first']['changed']!=rec['arms']['joined']['changed']:cases.append(x['row'])
        add(out/'all.jsonl',rec)
    write(out/'summary.json',dict(source=digest(path),excluded=len(responses)-stats['none']['n'],scores=stats,
                far_people=len(missed),rated_far=rated,first_differs_from_joined=cases))
    for k,v in stats.items():print(k,dict(v))
    print('far',len(missed),rated,'joined contrast',len(cases))
if __name__=='__main__':run(Path(sys.argv[1]))
