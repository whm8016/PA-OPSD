"""Conditional effect of substituting only the 4th (use) decision, holding the prior follow-up fixed."""
from .common import *
from .render import reconstruction
from .panels import sample
from .binding import request_id,message_hash
def run(out,stage,spoken):
    m=load(pin(stage,root=NEW));assert m['split']=='dev'
    refs=[x for x in rows(pin(stage,'samples.jsonl',NEW)) if x['collection']=='own' and x['turn']==3]
    orig=[x for x in rows(pin(spoken,'samples.jsonl',NEW)) if x['condition']=='own' and x['protocol']=='multi']
    usr={x['u']:x for x in sample('dev','validate01')}
    p={x['u']:x for x in orig}
    assert len(p)==len(orig)==21 and len(refs)==84
    fixed={(x['u'],x['condition'][-1]):x for x in rows(pin(spoken,'samples.jsonl',NEW)) if x['fixed']}
    records=[]
    for x in refs:
        u=x['u'];t=usr[u];y=p[u];code=x['adapted']
        assert x['prior']==y['plan'] and code[:3]+code[4:]==y['plan'][:3]+y['plan'][4:]
        h=message_hash([request_id(t,'own'),x['previous']])
        z=reconstruction(t,'own',code,h,y['math'],y['math_end'],variant='multi',turn_key=x['previous'])
        assert z['guard']==y['guard'] and z['link']['status']==x['gate']
        if x['event']!=None:
            card=fixed[u,code[2]]
            assert z['link']['event']['i']==x['event'] and z['link']['fact']==card['link']['fact']
            assert y['math']==card['math'] and z['link']['bridge']==card['link']['bridge']
        else:assert not z['guide']
        records.append(dict(u=u,q=x['q'],condition=x['variant'],prior=y['plan'],proposal=code,gate=x['gate'],strong=x['strong'],
            original=y['display'],display=z['display'],guard=z['guard'],raw=z['raw'],header=z['guide'],event=x['event'],
            label=y['label']['code'],near=x['near']))
    report={}
    for a in ['original','echo','attention','swap']:
        g=[x for x in records if x['condition']==a]
        assert len(g)==21
        seen=[x for x in g if x['display']!=None and x['header']]
        report[a]=dict(n=len(g),valid=sum(x['event']!=None for x in g),shown=len(seen),
            safe_choice=sum(x['strong'] for x in g),changed=sum(x['original']!=x['display'] for x in g),
            raw_math_error=sum(x['label'][1]=='E' for x in g),shown_ref_error=sum(x['label'][1]=='E' for x in seen),
            personal_assumption=sum('T' in x['label'] for x in seen),offer=Counter(x['gate'] for x in g))
    dump(out/'samples.jsonl',records);write(out/'groups.json',report)
    write(out/'verified.json',dict(source=stage,spoken=spoken,n=21,positions=[4],held_end=True,api=0,updates=0))
    print(report)
