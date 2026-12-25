"""Cross-check a read-only handoff. Never derive lessons or train supervision from its choices."""
from .common import *
from .ship import package
from collections import Counter
from statistics import mean
import math

HAND=BASE/'pedagogical_planning/decision_20261218_r1/handoff01'
SEAL='63ba1c38311257274ab46b7cb0ef7ad36b58e2b912cc0663d67c10c629d79b8d'
CONDS=('plain','neutral','privileged')

def equations():
    # Substitution with count/unit constraints checked independently from the question text.
    x=6;assert 5*x-x==24!=5*x+x
    x=5;assert 15*x-10==65==12*x+5!=15*x+10
    x=6;assert x-4-4==-2!=x-4+4
    x=8;assert (x+4)+(3*x-4)==x+3*x==32!=36
    x=4;assert 4*x+1==17!=4*x-1 and 0<1<x
    x=40;assert 49*x+19+x==2019!=49*x-19+x and 0<19<x and 49*x+19==1979
    return [
        ('5 * x - x = 24','5 * x + x = 24',6),
        ('15 * x - 10 = 12 * x + 5','15 * x + 10 = 12 * x + 5',5),
        ('x - 4 - 4 = -2','x - 4 + 4 = -2',6),
        ('x + 3 * x = 32','x + 3 * x = 36',8),
        ('4 * x + 1 = 17','4 * x - 1 = 17',4),
        ('49 * x + 19 + x = 2019','49 * x - 19 + x = 2019',40)]

def load_source():
    f=HAND/'delivery'
    assert sha(HAND/'verified.json')=='3f49dbce5b10a748da927093aa772c3a0c1036a20da997af58d65f92f8842dc5'
    assert SEAL==sha(f/'manifest.json')==read(HAND/'verified.json')['manifest']
    m=read(f/'manifest.json')
    assert m['adapter']==START and m['tokenizer']==sha(TOK) and m['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert m['train_only'] and not m['training'] and m['trace_mode']=='single' and m['api']==0
    assert len(m['files'])==6 and all(sha(f/k)==v for k,v in m['files'].items())
    assert m['offer_version']==read(HAND.parent/'binding02/verified.json')['release']
    a,b,c,d,e=[rows(f/(k+'.jsonl')) for k in ('inputs','trajectories','math_teacher_only','audit_only','separate_offer_examples')]
    assert len(a)==len(b)==len(c)==len({v['id'] for v in a})==6 and len(d)==18
    assert all(z['split']=='train' for z in a+b+c+e)
    assert len({v['id'] for v in e})==len(e)==73 and len(set((v['id'],v['condition']) for v in d))==18
    return a,b,c,{(v['id'],v['condition']):v for v in d},e,m

def prepare(out):
    a,b,c,d,e,m=load_source();tasks=[];answers=[]
    for i,(u,v,y,(t,f,h)) in enumerate(zip(a,b,c,equations(),strict=True)):
        assert u['id']==v['id']==y['id'] and u['id'] not in str(u['messages'])
        assert y['clue'] not in str(u['messages']) and u['input_ids']==prompt(u['messages'])
        assert y['correct']==t and y['foil']==f and y['correct_ids']==encode(t)+[151645] and y['foil_ids']==encode(f)+[151645]
        assert decode(v['trajectory'])==v['choice'] and len(v['trajectory'])==5
        assert v['on_policy']=='frozen_joint42_constrained_only' and len(u['input_ids'])+5==v['prefix_len']
        for token,letters,opts in zip(v['trajectory'],u['letters'],u['options'],strict=True):
            assert token in opts and [encode(j) for j in letters]==[[j] for j in opts]
        tails=[y['suffix'][k] for k in CONDS];assert len(tails[1])==len(tails[2])
        n=len(y['correct_ids']);assert n==len(y['foil_ids'])
        for key,tail in zip(CONDS,tails):
            w=d[u['id'],key];start=v['prefix_len']+len(tail)-1
            assert w['input_size']==start+1 and w['targets']==n and w['start']==start and w['stop_exclusive']==start+n
        order=(1,0,0,1,1,0)[i]
        labels=[y['correct_ids'],y['foil_ids']]
        tasks.append(dict(idx=i,messages=u['messages'],prompt=u['input_ids'],options=u['options'],tails=tails,
                          targets=[labels[order],labels[1-order]]))
        answers.append(dict(idx=i,id=u['id'],role=y['role'],substitute=h,answer=order,split='train'))
    # The separate interface offers aren't joined to these samples or sent to the GPU.
    dist=Counter();card=Counter()
    for item in e:
        q=item['card_prompt'];assert set(q)=={'cards','available','support_batches','choices'}
        assert bool(q['cards'])==q['available']
        dist[len(q['cards'])]+=1
        for v in q['cards']:
            assert set(v)=={'code','outcome','relation'} and v['code'] in ('K','V') and v['outcome'] in ('对','错')
            card[v['outcome']]+=1
    assert sum(dist.values())==73 and sum(card.values())==18
    lines(out/'samples.jsonl',answers);lines(out/'tasks.jsonl',tasks)
    write(out/'sealed.json',dict(source=SEAL,version=m['offer_version'],split='train',n=len(tasks),offers=dist,
          cards=card,updates=0,api=0,worker=sha(out/'code/handoff_gpu.py')))
    print('train-only prompts',len(tasks),'independent offers',dist,card)

def send(out,seal,mode,cert=None):
    info=read(use(seal,'sealed.json'));inputs=use(seal,'tasks.jsonl')
    assert info['source']==SEAL and info['worker']==sha(out/'code/handoff_gpu.py')
    assert mode in ('pilot','full')
    if mode=='full':
        a=read(use(cert,'verified.json'))
        assert a['source']==SEAL and a['task_hash']==sha(inputs) and a['mode']=='pilot' and a['worker']==info['worker']
    tasks=rows(inputs)[:2 if mode=='pilot' else 6]
    spec=dict(planned_updates=0,mode=mode,teacher_mode='joint',scope='cross_replay',seal=seal,
              task_hash=sha(inputs),cert=cert)
    package(out,tasks,spec,['handoff_gpu.py'],'handoff_gpu.py',900)

def verify(out,stage):
    spec,r,cfg,z=audit_gpu(stage)
    assert spec['scope']=='cross_replay' and z['unchanged'] and z['teacher']==spec['snapshot']
    assert cfg['trainable']==z['updates']==spec['planned_updates']==0
    seal=spec['seal'];info=read(use(seal,'sealed.json'));p=use(seal,'tasks.jsonl')
    assert sha(p)==spec['task_hash'] and info['worker']==spec['files']['handoff_gpu.py']
    a,b,c,d,_,_=load_source();n=spec['size']
    assert n==z['n']==(2 if spec['mode']=='pilot' else 6)
    assert rows(p)[:n]==rows(ROOT/stage/'payload/tasks.jsonl')
    obs=[];equ=[];errors=[]
    for i,(pred,ans) in enumerate(zip(rows(r/'reply.jsonl'),rows(use(seal,'samples.jsonl'))[:n],strict=True)):
        assert i==pred['idx']==ans['idx'] and ans['id']==b[i]['id']
        assert pred['actions']==b[i]['trajectory'] and len(pred['audit'])==5
        for j,g in enumerate(pred['audit']):
            assert g['chosen']==pred['actions'][j] and g['offset']==len(a[i]['input_ids'])+j-1
            member=g['top'] in a[i]['options'][j]
            assert member==b[i]['accepted_mask'][j] and (not member or g['chosen']==g['top'])
            errors.append(abs(g['legal_mass']-b[i]['legal_mass'][j]))
            obs.append(dict(idx=i,position=j,legal=member,free=decode([g['top']]),selected=decode([g['chosen']]),
                        mass=g['legal_mass'],recorded_status=b[i]['status']))
        for arm,v in zip(CONDS,pred['scores'],strict=True):
            w=d[ans['id'],arm];lp=v['lp'];k=v['divergence'];j=ans['answer']
            assert v['start']==w['start'] and v['stop']==w['stop_exclusive'] and len(lp[j])==len(lp[1-j])==w['targets']
            assert k==next(k for k,(ta,tb) in enumerate(zip(c[i]['correct_ids'],c[i]['foil_ids'])) if ta!=tb)
            right=sum(lp[j]);wrong=sum(lp[1-j]);margin=right-wrong;first=lp[j][k]-lp[1-j][k]
            errors.extend([abs(margin-w['margin']),abs(first-w['first'])])
            equ.append(dict(idx=i,arm=arm,start=v['start'],stop=v['stop'],right=right,wrong=wrong,
                         margin=margin,first=first,p=1/(1+math.exp(-margin))))
    assert len(obs)==5*n and len(equ)==3*n
    lines(out/'samples.jsonl',equ);lines(out/'plan.jsonl',obs)
    summary={arm:dict(wins=sum(t['margin']>0 for t in equ if t['arm']==arm),
        mean_margin=mean(t['margin'] for t in equ if t['arm']==arm)) for arm in CONDS}
    mass=[mean(t['mass'] for t in obs if t['position']==j) for j in range(5)]
    print('error',max(errors),'legal mass',mass,'choices',Counter(v['choice'] for v in b[:n]),summary)
    assert max(errors)<1.e-5 and all(math.isfinite(x) for x in errors)
    write(out/'verified.json',dict(source=SEAL,mode=spec['mode'],worker=info['worker'],task_hash=sha(p),n=n,
          max_abs=max(errors),api=0,updates=0,forced=sum(not t['legal'] for t in obs),mass=mass,results=summary))
def run(out,op,*args):
    {'prepare':prepare,'ship':send,'verify':verify}[op](out,*args)
