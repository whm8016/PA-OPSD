"""Realize a verified local decision. Never send the free-intro counterfactual to a learner."""
from .binding import (message_hash, decision, request_id, verify_event, math_input, fence, candidates)
from .cohort import recalc
from .common import *
def reconstruction(t,arm,plan,receipt,body,ended,*,variant='single',turn_key=None):
    # No answer keys, teacher notes, official scores or manual judgments in this function.
    if arm not in ('own','total','other','none','high','low','alias','reverse'):raise ValueError('arm')
    public=recalc(t)[1]
    if any(t['score'][k]!=v for k,v in public.items()):raise ValueError('stale state')
    if type(body)!=str or type(ended)!=bool:raise ValueError('malformed body')
    rid=request_id(t,arm)
    if variant=='single':ticket=rid
    elif variant=='multi' and type(turn_key)==str and re.fullmatch('[a-f0-9]{64}',turn_key):ticket=message_hash([rid,turn_key])
    else:raise ValueError('unknown variant')
    if receipt!=ticket:raise ValueError('request does not match this plan')
    link=decision(t,arm,plan,rid)
    if link['status']=='invalid_syntax':raise ValueError('no well-formed plan')
    e=link['event']
    if e is None:
        assert link['fact']==link['bridge']==''
    else:
        assert link['status']=='accepted' and verify_event(t,e)
        assert e==dict(candidates(t,arm))[plan[2]]['event']
        assert e['y']==int('答对了' in link['fact']) and (not e['y'])==('答错了' in link['fact'])
        assert e['t'].replace('T',' ') in link['fact'] and f"[{e['q']}]" in link['fact']
    pre=link['fact']+link['bridge']
    reason=fence(body,ended)
    return dict(link=link,guide=pre,plan=plan,guard=reason,raw=pre+body,display=(pre+body if reason=='keep' else None),
           prompt_fingerprint=message_hash(math_input(t,plan)),blocked_reference=not e and link['status']!='declined')
def objective(g):
    return dict(n=len(g),kinds=Counter(t['condition'] for t in g),accepted=sum(bool(x['link']['event']) for x in g),
        active=sum(x['display']!=None for x in g),references_visible=sum(bool(x['display'] and x['link']['event']) for x in g),
        none=sum(x['link']['status']=='declined' for x in g),refused=sum(x['blocked_reference'] for x in g),
        screen=Counter(t['guard'] for t in g),intro=len(set(t['intro'] for t in g if t['intro'])),bodies=len(set(t['key'] for t in g)))
def run(out,decision_stage,single,multi):
    from .panels import sample
    cfg=load(pin(decision_stage,root=NEW))
    who={x['u']:x for x in rows(pin(decision_stage,'samples.jsonl',NEW))}
    users={t['u']:t for t in sample(cfg['split'],load(pin(cfg['inputs'][0],root=NEW))['gate'])}
    assert len(who)==len(users)==cfg['n']
    results=[];meta={}
    for label,stage,i in [('single',single,0),('multi',multi,1)]:
        log=load(pin(stage,root=NEW))
        assert log['split']==cfg['split'] and log['params']==[cfg['inputs'][i]] and log['checked']
        data=rows(pin(stage,'samples.jsonl',NEW));part=[]
        for x in data:
            u=x['u'];t=users[u];c=x['condition'];fixed=c.startswith('fixed_')
            arm='own' if fixed else c
            p=who[u][label][arm]
            if fixed:
                assert label=='multi' and x['plan'][2]==c[-1] and x['link']['status']=='accepted'
                assert (x['plan'][:2],x['plan'][4])==(p['choice'][:2],p['choice'][4])
                assert x['plan'][3]==('P' if x['link']['event']['y']==1 else 'R')
            else:assert x['plan']==p['choice'] and x['link']==p['link']
            y=reconstruction(t,arm,x['plan'],p['receipt'],x['math'],x['math_end'],variant=label,turn_key=p['key'])
            assert x['guard']==y['guard'] and x['link']==y['link']
            if c=='none':assert not y['guide']
            free=y['link']['bridge']
            if arm=='own':
                assert (x['free_intro']!=None)==bool(y['link']['event'])
                free=(x['free_intro'] or '')+free+x['math']
                assert free.endswith(y['link']['bridge']+x['math'])
            else:free=None
            row={**x,**y,'stage':stage,'protocol':label,'fixed':fixed,'free_raw':free,
                 'free_visible':free if x['guard']=='keep' and x['intro_end']!=False else None}
            part.append(row)
        results+=part
        meta[label]={a:objective([x for x in part if x['condition']==a]) for a in ('own','total','other','none','high','low')}
        if label=='multi':
            meta['coverage_test']=objective([t for t in part if t['fixed']])
            assert meta['coverage_test']['n']==sum(len(t['candidates']) for t in users.values())
    dump(out/'samples.jsonl',results)
    write(out/'groups.json',meta);write(out/'verified.json',dict(split=cfg['split'],n=len(users),
      rows=len(results),inputs=[decision_stage,single,multi],api=0,updates=0))
    print('natural',meta['single']['own'],meta['multi']['own'],'explicitly fixed',meta['coverage_test'])
