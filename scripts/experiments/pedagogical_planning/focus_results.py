"""Keep plans and evidence fixed. Report wording separately from decisions, not a new score."""
from .common import *
from .focus_audit import strip_intro,PLAN_FOCUS

def compare(g,a,b):
    by={(r['u'],r['condition']):r for r in g}
    assert len(by)==len(g)
    effects=Counter();details=[]
    for u in sorted({t['u'] for t in g}):
        x=by[u,a];y=by[u,b]
        assert x['q']==y['q']
        changed=[i for i in (0,1,4) if x['plan'][i]!=y['plan'][i]]
        dif=dict(changed_teaching_plan=bool(changed),changed_help=0 in changed,changed_start=1 in changed,
                 changed_follow=4 in changed,only_start=changed==[1],changed_prefix=x['prefix']!=y['prefix'])
        for name in ('prior','current'):
            s=x[name];t=y[name]
            dif[name+'_wording']=s!=t
            dif[name+'_stripped']=strip_intro(s)!=strip_intro(t)
            dif[name+'_complete']=(x['prefix']+s)!=(y['prefix']+t)
        effects.update(dif)
        if any(dif.values()):
            details.append(dict(u=u,q=x['q'],before=x['plan'],after=y['plan'],**dif))
    return dict(n=len({t['u'] for t in g}),**effects,details=details)

def run(out,stage,prior):
    approved=load(pin(stage,root=NEW));released=load(pin(approved['package'],root=NEW))
    draft=load(pin(released['stage'],root=NEW))
    assert draft['protocol']==sha(PLAN_FOCUS)
    choices=load(pin(stage,'outputs.json',NEW))
    readout=approved['readout']
    old=rows(pin(prior,'samples.jsonl',NEW));all_records=[]
    def add(u,q,scheme,cond,plan,z,head):
        a,b=z['prior'],z['current']
        assert a['gate']==b['gate']
        assert a['shown']==z['prefix']+a['body'] and b['shown']==z['prefix']+b['body']
        item=dict(u=u,q=q,scheme=scheme,condition=cond,plan=plan,prefix=head,prior=a['body'],current=b['body'],
             full_prior=head+a['body'],full_current=head+b['body'])
        all_records.append(item)
        return item
    for t in old:
        # These headers come from the prior experiment. Do not resolve codes using the new event library.
        p=t['plan'];k=p[:2]+'XN'+p[-1]
        z=choices[str(t['u'])+'_'+k]
        assert not z['prefix'] and z['prior']['body']==t['text']
        r=add(t['u'],t['q'],t['protocol'],t['condition'],p,z,t['header'])
        assert r['full_prior']==t['now']
    assert len(all_records)==192
    new=rows(pin(readout,'samples.jsonl',NEW))
    for t in new:
        p=t['out']['action'];z=choices[str(t['u'])+'_'+p]
        assert p[1]=='C' and p[-1]=='F' and t['out']==z['prior']
        add(t['u'],t['q'],t['style'],t['arm'],p,z,z['prefix'])
    assert len(new)==228
    selected=rows(pin(readout,'examples.jsonl',NEW));extra=[]
    for t in selected:
        for variant,r in t['portable'].items():
            p=r['action'];z=choices[str(t['u'])+'_'+p];assert r==z['prior']
            if variant in ('long_both','short_help'):
                also=next(x for x in all_records if x['u']==t['u'] and x['condition']=='own' and x['scheme']==variant.split('_')[0])
                assert also['full_current']==z['current']['shown']
            extra.append(dict(u=t['u'],q=t['q'],variant=variant,**z))
    assert len(extra)==57
    groups={}
    for scheme in ['single','multi','long','short']:
        g=[t for t in all_records if t['scheme']==scheme]
        own=[t for t in g if t['condition']=='own']
        conditions=['total','other','none'] if scheme in ['single','multi'] else ['total','other','recent']
        labels=[('own',k) for k in conditions]+[('low','high'),('own','low'),('own','high')]
        assert len(own)==(16 if scheme in ['single','multi'] else 19)
        groups[scheme]=dict(n=len(own),plans=Counter(t['plan'] for t in own),
            changed_by_writer=sum(strip_intro(t['prior'])!=strip_intro(t['current']) for t in own),
            changes={a+'_to_'+b:compare(g,a,b) for a,b in labels})
    assert all(not c['current_stripped'] for c in groups['long']['changes'].values())
    sel={}
    for var in {r['variant'] for r in extra}:
        subset=[r['current'] for r in extra if r['variant']==var]
        sel[var]=dict(n=len(subset),gates=Counter(r['gate'] for r in subset),reference=sum(r['reference'] for r in subset),
            relation_first=sum(r['relation'] for r in subset),actions=Counter(r['action'][0] for r in subset))
    dump(out/'samples.jsonl',all_records)
    dump(out/'additional.jsonl',extra)
    write(out/'groups.json',groups)
    report=['# 同一人的原计划与两种程序输出','','共 16 人旧版两种计划、19 人新版两种读法，学生有重叠。只列本人条件。旧版保留原先核过的头部，不用旧代号去查新状态。新版保留同一个实际引用。这里的变化不等于正文得分变化。','']
    for k,label in [('long','中文整句'),('short','简写帮助，整句用途'),('multi','逐项选择'),('single','一次连写')]:
        report.extend(['## '+label,'','| 序号 | 当前题 | 原计划 | 历史引导，两份共享 | 原数学句 | 可选数学句 |','|---|---|---|---|---|---|'])
        for r in all_records:
            if r['condition']!='own' or r['scheme']!=k:continue
            report.append('| '+' | '.join(str(r[f] or '无') for f in ('u','q','plan','prefix','prior','current'))+' |')
        report.append('')
    text(out/'并排回放.md','\n'.join(report))
    meta=dict(stage=stage,readout=readout,prior=prior,total=len(all_records)+len(extra),old=len(old),latest=len(new),
       additional=len(extra),groups=sel,api=0,updates=0,protocol=sha(PLAN_FOCUS))
    write(out/'verified.json',meta);print(meta)
