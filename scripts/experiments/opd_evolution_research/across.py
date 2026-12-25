"""Replication of the *difference* between trained adapters, conditional on the two seeds."""
from contextlib import ExitStack
from safetensors import safe_open
from .common import *
from .geometry import dist,weightpath,parent
import math

def contrast(a,b,c,d,sq):
    # Compare (a-b) and (c-d) in the space of already scaled BA matrices.
    x,y=sq(a,b),sq(c,d)
    assert x>0 and y>0
    dot=(sq(a,d)+sq(b,c)-sq(a,c)-sq(b,d))*.5
    cos=dot/math.sqrt(x*y)
    assert abs(cos)<=1.000001
    return dict(norm_42=math.sqrt(x),norm_314=math.sqrt(y),cos=cos,distance=math.sqrt(max(0,x+y-2*dot)))
def run(out,*sources):
    stages={};weights={'origin':parent()};known={}
    for stage in sources:
        s=read(use(stage,'verified.json'))
        assert s['mode']=='formal' and s['ok'] and s['teacher']==weights['origin']['weights']
        phase,seed=s['phase'],s['seed']
        assert seed in ('42','314') and (phase,seed) not in stages
        stages[phase,seed]=s['stage']
        start=read(ROOT/s['stage']/'payload/bind.json')['parents'][seed]
        key='live_'+seed if phase=='second' else 'origin'
        assert start==weights[key] and all(v['start']==start['weights'] for v in s['models'].values())
        for a,v in read(use(stage,'weights.json')).items():
            name=('n' if phase=='material' else '')+a
            assert name not in weights and v['weights']==s['models'][a]['end']
            weights[name]=v;known[name,key]=s['models'][a]['delta']['effective_l2']
    assert len(weights) in (13,17)
    with ExitStack() as stack:
        handles={}
        for label,v in weights.items():
            f=weightpath(v)
            for k in ('adapter_model.safetensors','adapter_config.json'):assert sha(f/k)==v['files'][k]
            z=read(f/'adapter_config.json')
            assert (z['lora_alpha'],z['r'])==(16,8) and not z.get('use_rslora') and not z.get('use_dora')
            handles[label]=stack.enter_context(safe_open(str(f/'adapter_model.safetensors'),framework='np'))
        changes=dist(handles)
    lines(out/'layers.jsonl',changes)
    def sq(a,b):
        if a==b:return 0.
        v=[x['sq'] for x in changes if {a,b}=={x['a'],x['b']}]
        assert len(v)==196
        return math.fsum(v)
    for k,y in known.items():assert math.isclose(sq(*k),y*y,rel_tol=1.e-5)
    comparisons=[]
    for a,b in [('ce','origin'),('fixed','origin'),('live','origin'),('live','fixed'),('fixed','ce'),('live','ce'),
       ('continue','live'),('neutral','live'),('lesson','live'),('lesson','neutral'),('lesson','continue'),
       ('neutral','continue'),('fixed','nfixed'),('live','nlive'),('nlive','nfixed')]:
        k=[v+'_'+seed if v!='origin' else v for seed in ['42','314'] for v in (a,b)]
        if not all(t in weights for t in k):continue
        r=contrast(*k,sq)
        comparisons.append(dict(test=a,base=b,points=k,cross_test=sq(k[0],k[2])**.5,cross_base=sq(k[1],k[3])**.5,**r))
        print(a,b,*(round(y,4) for y in r.values()))
    lines(out/'samples.jsonl',comparisons)
    write(out/'info.json',dict(input=sources,models=weights,scope='effective adapter contrasts only, not output gains',api=0,steps=0))
