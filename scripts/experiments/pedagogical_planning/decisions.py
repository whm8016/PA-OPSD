"""Student-level planning effects; all field differences include their downstream dependencies."""
from .common import *
from .binding import *
from .panels import sample
import math,statistics,itertools
from .cohort import recalc
from .events import verify_event,bank
def event(x):
    e=x['link']['event'];return e['i'] if e else None
def answer(x):
    a=x['choice']
    return a[0]+a[1]+a[4]
def concept(x):
    return (answer(x),x['proposed_event'],x['choice'][3])
def present(x):
    return (answer(x),event(x))
def group_stats(z):
    return dict(n=len(z),asked=Counter(t['choice'][0] for t in z),starts=Counter(t['choice'][1] for t in z),
       code=Counter(t['choice'][2] for t in z),purpose=Counter(t['choice'][3] for t in z),follow=Counter(t['choice'][4] for t in z),
       actual=Counter(t['link']['status'] for t in z),chosen_wrong_reviews=sum(t['choice'][3]=='R' and event(t)!=None for t in z),
       invalid_intent=sum(t['choice'][2]!='X' and t['proposed_event']==None for t in z),
       with_candidates=sum(bool(t['mapping']) for t in z),valid_proposal=sum(t['proposed_event']!=None for t in z),
       all_legal=sum(all(t['legal_top']) for t in z),legal_count={s:sum(t['legal_top'][j] for t in z) for j,s in enumerate(SLOT)},
       natural_evidence=sum(t['legal_top'][2] and t['legal_top'][3] and event(t)!=None for t in z),
       accepted_without_mask=sum(all(t['legal_top']) and event(t)!=None for t in z),
       mean_mass={s:statistics.mean(t['legal_mass'][j] for t in z) for j,s in enumerate(SLOT)},
       inferred_help={k:statistics.mean(t['prob'][0][k] for t in z) for k in 'AHU'})
def contrast(g,left,right,tests):
    if not g:return dict(n=0)
    pairs=[(x[left],x[right]) for x in g]
    a=[x['choice'][0]+y['choice'][0] for x,y in pairs];b=[t[0]!=t[1] for t in a]
    ph=lambda t:t['prob'][0]['A']-t['prob'][0]['H']
    ds=[ph(x)-ph(y) for x,y in pairs]
    supported=[(x,y) for x,y in pairs if x['proposed_event']!=None and y['proposed_event']!=None]
    common=[(x,y) for x,y in pairs if event(x)!=None and event(y)!=None]
    non_tie=[not any(tests[v['key']][0]['near'] or tests[v['key']][0]['flip'] for v in p) for p in pairs]
    return dict(n=len(g),unique_questions=len({x['q'] for x in g}),different_prompt=sum(x['key']!=y['key'] for x,y in pairs),
        assistance_change=sum(b),transition=Counter(a),unambiguous=sum(non_tie),clear_changes=sum(x and y for x,y in zip(non_tie,b)),
        raw_letter_change=sum(x['choice']!=y['choice'] for x,y in pairs),
        start_change=sum(x['choice'][1]!=y['choice'][1] for x,y in pairs),
        purpose_change=sum(x['choice'][3]!=y['choice'][3] for x,y in pairs),
        follow_change=sum(x['choice'][4]!=y['choice'][4] for x,y in pairs),
        normalized_change=sum(concept(x)!=concept(y) for x,y in pairs),
        proposed_event_change=sum(x['proposed_event']!=y['proposed_event'] for x,y in pairs),
        valid_both=len(supported),valid_both_change=sum(x['proposed_event']!=y['proposed_event'] for x,y in supported),
        accepted_event_change=sum(event(x)!=event(y) for x,y in pairs),
        accepted_both=len(common),accepted_both_change=sum(event(x)!=event(y) for x,y in common),
        body_input_change=sum(answer(x)!=answer(y) for x,y in pairs),
        display_input_change=sum(present(x)!=present(y) for x,y in pairs),
        mean_A_minus_H_change=statistics.mean(ds),net_to_ask=sum(v>1e-7 for v in ds),net_to_hint=sum(v< -1e-7 for v in ds))
def summarize(group,protocol,tests):
    g=[dict(q=x['q'],**x[protocol]) for x in group]
    o={a:group_stats([t[a] for t in g]) for a in NAMES}
    d={};qdetail={}
    for e in ['reverse','alias','none','total','other']:
        d['own_'+e]=contrast(g,'own',e,tests)
        if e in ('reverse','alias','none'):
            for n in (0,1,2):
                sub=[t for t in g if len(t['own']['mapping'])==n]
                d['n%d_%s'%(n,e)]=contrast(sub,'own',e,tests)
        if e in ('other','total'):
            d['changed_'+e]=contrast([t for t in g if t['own']['key']!=t[e]['key']],'own',e,tests)
    d['high_low']=contrast(g,'high','low',tests)
    for q in sorted(set(x['q'] for x in group)):
        p=[x for x in group if x['q']==q]
        if len(p)<2:continue
        qdetail[q]=[dict(u=t['u'],score=t['scores']['own'],help=t[protocol]['own']['choice'][0],
               move=answer(t[protocol]['own']),selected=event(t[protocol]['own'])) for t in p]
    return dict(arms=o,contrasts=d,within=qdetail)
def run(out,single,multi):
    ss=load(pin(single,root=NEW));mm=load(pin(multi,root=NEW))
    assert ss['checked'] and mm['checked'] and ss['split']==mm['split'] and mm['params']==[single]
    assert mm['gate']==ss['gate'] and mm['mode']=='turn' and ss['mode']=='plan'
    originals=sample(ss['split'],ss['gate'])
    tests={a:defaultdict(dict) for a in ('single','multi')}
    smaps={t['key']:t['baseline'] for t in rows(pin(multi,'samples.jsonl',NEW))}
    for z in rows(pin(multi,'replay.jsonl',NEW)):
        for a in ('single','multi'):
            tests[a][smaps[z['key']] if a=='single' else z['key']][z['j']]=z[a]
    table={};report={}
    relations=[r.split('\t') for r in read(HERE/'relationships.tsv').splitlines()]
    rel={q:dict(family=f,relation=b,note=n) for q,f,b,n in relations}
    items=rows(pin(load(pin(ss['gate'],root=NEW))['roster'],'items.jsonl',NEW))
    assert len(rel)==len(relations)==len(items)==48 and all(rel[t['q']]['family']==t['family']==family(t['q']) for t in items)
    dump(out/'topics.jsonl',[dict(**t,relation=rel[t['q']]['relation'],note=rel[t['q']]['note']) for t in items])
    for label,stage in [('single',single),('multi',multi)]:
        entries=rows(pin(stage,'samples.jsonl',NEW))
        table[label]={(x['u'],x['condition']):x for x in entries}
        assert len(table[label])==len(entries)==len(originals)*8
        stats=Counter();raw=rows(NEW/load(pin(stage,root=NEW))['gpu']/'result/answers.jsonl')
        for p in raw:
            assert len(tests[label][p['key']])==5
            for i,v in enumerate(p['trace']):
                stats[SLOT[i]+'_eos']+=int(v['top'] in (151643,151645))
                stats[SLOT[i]+'_natural']+=int(v['top'] in v['options'])
        report[label+'_unique']=dict(tasks=len(raw),**stats)
    data=[]
    for p in originals:
        key0=p['u'];record=dict(u=key0,q=p['q'],t=p['t'],scores=p['score'],evidence=p['candidates'],
                      n_history=p['batches'],family=p['family'],stem=bank()[p['q']]['body'])
        assert recalc(p)[1]['own']==p['score']['own']
        for label in table:
            plans={a:table[label][key0,a] for a in NAMES}
            for arm,x in plans.items():
                assert x['q']==p['q']
                h=request_id(p,arm)
                assert x['receipt']==(h if label=='single' else message_hash([h,x['key']]))
                link=decision(p,arm,x['choice'],h);assert x['link']==link
                if link['event']:assert arm!='none' and verify_event(p,link['event'])
                if x['choice'][2]=='X':assert not link['event']
            record[label]=plans
        data.append(record)
    dump(out/'samples.jsonl',data)
    for label in table:report[label]=summarize(data,label,tests[label])
    diff={}
    for a in NAMES:
        pairs=[(t['single'][a],t['multi'][a]) for t in data]
        diff[a]=dict(transition=Counter(x['choice'][0]+y['choice'][0] for x,y in pairs),
           math_change=sum(answer(x)!=answer(y) for x,y in pairs),normalized_change=sum(present(x)!=present(y) for x,y in pairs))
    report['change_protocol']=diff;write(out/'groups.json',report)
    write(out/'verified.json',dict(inputs=[single,multi],n=len(data),split=ss['split'],items=48,
                   table=sha(HERE/'relationships.tsv'),api=0,updates=0))
    for label in table:
        t=report[label];print(label,t['arms']['own']['asked'],t['arms']['own']['actual'],
        {k:t['contrasts'][k].get('assistance_change') for k in ['own_total','own_other','high_low','own_alias','n2_reverse']})
