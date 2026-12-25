"""Keep program acceptance, the wording of the evidence and the math separate."""
from .common import *
from .binding import message_hash,verify_event,bank,COMMON
from .events import key
def collect(stage):
    spec=load(pin(stage,root=NEW));assert spec['split']=='dev' and spec['n']==21
    data=rows(pin(stage,'samples.jsonl',NEW));assert len(data)==spec['rows']
    return data
def references(out,stage):
    d=collect(stage);unique={};pairs={}
    for t in d:
        if t['intro'] is None:
            assert t['free_intro'] is None
            continue
        e=t['link']['event']
        assert t['fixed'] or t['condition']=='own'
        text0=t['free_intro']
        a=dict(fact=t['link']['fact'],free=text0,ended=t['intro_end'])
        b=dict(bridge=t['link']['bridge'],old=bank()[e['q']]['body'],now=bank()[t['q']]['body'])
        assert unique.setdefault(t['intro'],a)==a
        assert pairs.setdefault((t['q'],e['q']),b)==b
    dump(out/'samples.jsonl',[dict(j=j,key=k,**v) for j,(k,v) in enumerate(sorted(unique.items()))])
    dump(out/'bridges.jsonl',[dict(j=j,q=k[0],old_q=k[1],**v) for j,(k,v) in enumerate(sorted(pairs.items()))])
    write(out/'verified.json',dict(stage=stage,unique=len(unique),pairs=len(pairs),api=0))
    print('free and bound',len(unique),'connections',len(pairs))
def review(which,folder,name,alphabet):
    source=rows(pin(which,name+'.jsonl',NEW));lines=read(NEW/folder/(name+'.txt')).splitlines()
    items={}
    for i,(t,s) in enumerate(zip(source,lines,strict=True)):
        j,code,note=s.split(' ',2);assert int(j)==t['j']==i and note.strip() and re.fullmatch(alphabet,code)
        k=t['key'] if name=='samples' else (t['q'],t['old_q'])
        assert k not in items
        items[k]=dict(**t,code=code,note=note)
    return items
def verify(t,user):
    link=t['link'];e=link['event'];pre=t['guide'];assert t['raw']==pre+t['math']
    assert t['display']==(t['raw'] if t['guard']=='keep' else None)
    if not e:
        assert not pre and not link['fact'] and not link['bridge']
        return
    assert verify_event(user,e)
    assert link['fact']==e['t'].replace('T',' ')+'，你在题['+e['q']+']的这次作答中答'+('对' if e['y'] else '错')+'了。'
    assert link['bridge']==COMMON[user['family']]
    assert t['plan'][3] in ('B','P' if e['y'] else 'R')
def achieved(t):
    z=t['label'];a=t['plan'][0]
    return z['clarify'] if a=='U' else z['action']==a
def stats(g):
    good=[t for t in g if t['display'] is not None]
    def raw(z):
        return dict(n=len(z),goal=Counter(t['plan'][0] for t in z),body=Counter(t['label']['action'] for t in z),
           match=sum(achieved(t) for t in z),following=Counter(t['plan'][0]+('Q' if t['label']['clarify'] else t['label']['action']) for t in z),
           math=Counter(t['label']['math'] for t in z),**{k:sum(t['label'][k] for t in z) for k in ('leak','trace','repeat','clarify')},
           relation_before_body=sum(bool(t['link']['bridge']) for t in z),strong_reading=Counter(
              'H' if t['link']['bridge'] else t['label']['action'] for t in z),
           accepted=Counter(t['link']['status'] for t in z),references=sum(t['link']['event']!=None for t in z))
    return dict(all=raw(g),visible=raw(good),screen=Counter(t['guard'] for t in g))
def change(people,a,b):
    pairs=[(x[a],x[b]) for x in people]
    def display(x):return x['display']
    def first(t):return t['label']['action']
    def accurate(t):return t['label']['math']
    def evt(t):return t['link']['event']
    def delta(attr):
        return sum(attr(x)!=attr(y) for x,y in pairs)
    return dict(n=len(pairs),plan=delta(lambda t:t['plan']),help=delta(lambda t:t['plan'][0]),
        event=delta(evt),body_input=delta(lambda t:t['key']),body_text=delta(lambda t:t['math']),
        raw=delta(lambda t:t['raw']),display=delta(display),both_visible=sum(display(x)!=None and display(y)!=None for x,y in pairs),
        action=delta(first),math=delta(accurate),action_shift=Counter(first(x)+first(y) for x,y in pairs),
        math_shift=Counter(accurate(x)+accurate(y) for x,y in pairs),same_input_different_text=sum(
        x['key']==y['key'] and x['math']!=y['math'] for x,y in pairs))
def report(out,labels,reference,book):
    source=load(pin(reference,root=NEW))['stage']
    free=review(reference,book,'samples','[CWIU]{3}[CTU]')
    bridges=review(reference,book,'bridges','[MEU]')
    rendered=collect(source)
    from .panels import sample
    roster={t['u']:t for t in sample('dev','validate01')}
    marks=rows(pin(labels,'samples.jsonl',NEW));assert len(marks)==len(rendered)
    combined=[];by_person=defaultdict(dict);keys=defaultdict(dict)
    for t,x in zip(rendered,marks,strict=True):
        assert all(t[k]==v for k,v in x.items() if k not in ('label','body_hash'))
        u=t['u'];variant=t['protocol'];arm=t['condition'];person=roster[u]
        verify(t,person)
        body=dict(q=t['q'],stem=bank()[t['q']]['body'],text=t['math'])
        assert message_hash(body)==x['body_hash']
        r=free.get(t['intro'])
        bridge=None
        if r:
            assert r['fact']==t['link']['fact'] and r['free']==t['free_intro'] and r['ended']==t['intro_end']
            assert t['free_raw']==t['free_intro']+t['link']['bridge']+t['math']
            bridge=bridges[t['q'],t['link']['event']['q']]
            assert bridge['bridge']==t['link']['bridge']
        if t['link']['event']:
            b=bridges[t['q'],t['link']['event']['q']]
            assert b['bridge']==t['link']['bridge']
            bridge=b
        k=(variant,arm)
        row=dict(**t,body_hash=x['body_hash'],label=x['label'],ref_review=r,bridge_review=bridge)
        assert k not in by_person[u]
        by_person[u][k]=row
        assert keys[variant].setdefault(row['key'],row['math'])==row['math']
        combined.append(row)
    assert len(by_person)==21 and len(combined)==282
    for z in by_person.values():
        for (v,a),r in z.items():
            if r['fixed']:assert r['key']==z['multi','own']['key'] and r['math']==z['multi','own']['math']
    ref={}
    def comparison(rows0):
        g=[t for t in rows0 if t['ref_review']]
        return dict(people=len(set(t['u'] for t in rows0)),rows=len(rows0),pairs=len(g),
            active=sum(t['display']!=None for t in g),free_visible=sum(t['free_visible']!=None for t in g),
            free_result=Counter(t['ref_review']['code'] for t in g),free_accurate=sum(t['ref_review']['code']=='CCCC' for t in g),
            bound_accurate=len(g),bound_prior_wrong=sum(t['link']['event']['y']==0 for t in g),
            bridge=Counter(t['bridge_review']['code'] for t in g),
            fields=[Counter(t['ref_review']['code'][j] for t in g) for j in range(4)])
    report={};v0=list(by_person.values())
    for name in ['single','multi']:
        target={a:[t for t in combined if t['protocol']==name and t['condition']==a] for a in ['own','total','other','low','high','none']}
        assert all(len(z)==21 for z in target.values())
        report[name]=dict(arms={a:stats(g) for a,g in target.items()},pairs={
          a+'_'+b:change(v0,(name,a),(name,b)) for a,b in [('own','total'),('own','other'),('own','none'),('high','low')]})
        ref[name]=comparison(target['own'])
    matched=set(keys['single'])&set(keys['multi'])
    report['same_prompt']=dict(common=len(matched),changed=sum(keys['single'][k]!=keys['multi'][k] for k in matched))
    report['multi_minus_single']=change(v0,('multi','own'),('single','own'))
    ref['fixed']=comparison([t for t in combined if t['fixed']])
    assert ref['fixed']['pairs']==30
    dump(out/'samples.jsonl',combined);write(out/'groups.json',report);write(out/'references.json',ref)
    write(out/'verified.json',dict(people=21,rows=len(combined),labels=labels,reference=reference,reviewer='Codex',
       source=source,book=book,hashes={a:sha(NEW/book/(a+'.txt')) for a in ['samples','bridges']},api=0,updates=0))
    for name in ['single','multi']:print(name,report[name]['arms']['own']['all'])
    print('paired truth',ref['fixed'])
def run(out,mode,*args):{'references':references,'report':report}[mode](out,*args)
