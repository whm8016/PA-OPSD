"""One portable read-only local viewer. No regrading, model, online font, or external page."""
from .common import *
from .events import bank
from .structure import ARMS as CONDITIONS,memo
from .state_release import package
def compact(x,fields):return {k:x[k] for k in fields.split()}
def readstage(stage,file='samples.jsonl'):return rows(pin(stage,file,NEW))
def data(spoken,decision,struct,parts,registry,matched,replayed):
    detail=load(pin(spoken,root=NEW));assert detail['people']==21
    assert load(pin(detail['source'],root=NEW))['inputs'][0]==decision
    a=readstage(decision)
    cases={}
    def base(t):
        u=t['u'];q=t['q']
        case=cases.setdefault(u,dict(u=u,q=q,question=bank()[q]['body'],image=bool(bank()[q]['image'])))
        assert case['q']==q
        return case
    for t in a:
        s=base(t);events={}
        s['scores']=t['scores'];s['n_history']=t['n_history'];s['cards']=[]
        for x in t['evidence']:
            e=x['event']
            events[e['i']]=e['q']
            s['cards'].append(dict(when=e['t'].replace('T',' '),q=e['q'],outcome='答对' if e['y'] else '答错',body=bank()[e['q']]['body']))
        s['plans']={}
        for proto in ['single','multi']:
            node={}
            for c,p in t[proto].items():
                node[c]=dict(choice=p['choice'],selected=events.get(p['proposed_event']),status=p['link']['status'],
                   used=p['link']['event']['q'] if p['link']['event'] else None,mapping={k:events[i] for k,i in p['mapping'].items()},
                   legal=p['legal_top'],mass=p['legal_mass'])
            s['plans'][proto]=node
        s['fixed']=[]
    for r in readstage(spoken):
        s=base(r)
        if r['fixed']:
            s['fixed'].append(dict(q=r['link']['event']['q'],free=r['free_intro'],bound=r['link']['fact'],bridge=r['link']['bridge'],
                      reason=r['ref_review']['note'],relation=r['bridge_review']['note'],ended=r['intro_end']))
        else:
            z=s['plans'][r['protocol']][r['condition']]
            assert z['choice']==r['plan']
            z.update(math=r['math'],header=r['guide'],guard=r['guard'],display=r['display'],code=r['label']['code'],note=r['label']['note'])
    for t in readstage(matched):
        s=base(t);slot=s['plans'][t['protocol']][t['condition']]
        assert slot['choice']==t['plan'] and slot['math']==t['previous'] and slot['header']==t['header']
        slot['written']=t['text'];slot['program_guard']=t['screen']
    for t in readstage(replayed):
        s=base(t)
        s.setdefault('purpose',{})[t['condition']]=compact(t,'gate prior proposal near header')
    active=[t for t in readstage(registry) if t['split']=='dev']
    for t in active:
        s=base(t);s['role_events']=[dict(q=x['q'],when=x['time'].replace('T',' '),bridge=x['bridge'],
              outcome='答对' if x['correct'] else '答错') for x in t['events']]
        m=package()[1].get_item(t['q'])['math'];s['memo']=memo(m)[1]
        s['conditions']={};s['matches']={}
    meta=load(pin(struct,root=NEW))
    for x in readstage(meta['revealed']):
        s=base(x);s['conditions'][x['condition']]=dict(math=x['math'],guard=x['guard'],code=x['label']['code'],note=x['label']['note'])
    for x in readstage(struct):
        s=base(x);s['matches'][x['arm']+'_'+x['action']]=bool(x['pass_main'])
    pub={t['u']:t for t in frozen()}
    predictions=model_data()
    for x in readstage(parts):
        s=base(x);t=predictions[x['u']-561]
        assert t['id']==pub[x['u']]['id']
        text0=t['content'];k=text0.index(x['anchor'])
        s['clause']=dict(**compact(x,'orig_good anchor other why nt generated_prefix'),context=text0[:k],
                gap={c:x[c]['margin'] for c in ['plain','neutral','structure']})
        s['policy']=pub[x['u']]['choice']
    individuals=sorted(cases.values(),key=lambda x:x['u'])
    assert len(cases)==24
    assert sum('plans' in x for x in individuals)==21 and sum(len(x.get('fixed',[])) for x in individuals)==30
    assert sum('clause' in t for t in individuals)==19
    for x in individuals:
        if 'conditions' in x:assert len(x['conditions'])==len(x['matches'])==8
        if 'plans' in x:
            for p in x['plans'].values():
                assert all(('math' in z)==(a not in ['reverse','alias']) for a,z in p.items())
    return individuals
def run(out,*inputs):
    assert len(inputs) in (7,8)
    result=data(*inputs[:7]);sizes=[21,19,19]
    if len(inputs)>7:
        stage=inputs[7]
        cert=load(pin(stage,root=NEW))
        assert cert['split']=='dev' and cert['n']==19
        entries={x['u']:x for x in readstage(stage,'examples.jsonl')}
        assert set(entries)=={t['u'] for t in result if 'clause' in t}
        definitions=load(pin(stage,'choices.json',NEW))
        for t in result:
            if t['u'] in entries:
                v=entries[t['u']]
                assert v['q']==t['q'] and v['question']==t['question']
                t['lex']=v
                t['options']=definitions
        sizes.append(len(entries))
    dump(out/'samples.jsonl',result)
    j=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e')
    html=HERE/'casebook.html'
    shutil.copyfile(html,out/'code/casebook.html')
    template=read(out/'code/casebook.html')
    assert template.count('@@APP@@')==1
    page=out/'从状态到讲解.html';text(page,template.replace('@@APP@@',j))
    write(out/'verified.json',dict(n=len(result),groups=sizes,file=sha(page),template=sha(html),inputs=inputs,
          api=0,updates=0));print('local casebook',len(result),page.stat().st_size)
