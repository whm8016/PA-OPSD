"""Regression tests for paired units, prefix readout, allocation and gradient masks."""
from scripts.experiments.tutor_admit.score import p_exact,admission,ARMS
from scripts.experiments.tutor_admit.prepare import choose,mass,batch_plan,pool
from scripts.experiments.tutor_admit.probe import cohort,select,elements,exposed,hits
from pathlib import Path
import torch,ast
from collections import Counter
def test_flip():
    assert p_exact([0,0])==1
    assert p_exact([1,1,1])==.25
    assert p_exact([2,-2])==1
    assert p_exact([2,2,0])==.5
def test_select():
    m={k:dict(ok=1,joint=0,use=1,math=0,assume=2,history=1,direct=0,copy=0) for k in ARMS}
    m['pair'].update(ok=5,joint=1,use=2)
    assert admission(m)['passed']
    m['pair'].update(assume=3)
    assert not admission(m)['passed']
def test_rule():
    assert choose('', 'M','D')=='all'
    assert choose('A','','M')=='history'
    assert choose('H','A','')=='history'
    assert choose('H','M','M')=='hint'
    assert choose('A','?','M')=='all'
    assert choose('A','H','A')=='all'
    assert choose('H','A','HD')=='hint'
def test_order():
    ts=[dict(i=i,step=[1]*10,boundary=i%5+1) for i in range(24)]
    dec={i:['all','history','hint'][i%3] for i in range(24)}
    plans={a:sum(batch_plan(ts,dec,1,a),[]) for a in ['live','once','perm','fixed']}
    assert plans['fixed']==plans['live']
    assert all([r['i'] for r in xs]==[r['i'] for r in plans['live']] for xs in plans.values())
    assert Counter(r['mode'] for r in plans['live'])==Counter(r['mode'] for r in plans['perm'])
    assert all(r['from_i']!=r['i'] for r in plans['perm'])
    assert all(r['mass']==ts[r['i']]['boundary']/10 for r in plans['once'])
def test_cross_student():
    ts,_=select();xs=cohort();ps=pool()
    assert len({r['id'].split('||')[0] for r in ts+xs+ps})==30+24+79
    ex=exposed([x for t in ts for x in elements(t)])
    assert not any(hits(y,ex) for t in xs for y in elements(t))
def test_gradient():
    # Run the identical function without importing the remote-only GPU dependencies.
    src=Path('scripts/experiments/tutor_admit/cycle.py')
    nodes=[x for x in ast.parse(src.read_text('utf8')).body if isinstance(x,ast.FunctionDef) and x.name in ('weights','terms')]
    env={'torch':torch,'F':torch.nn.functional}
    exec(compile(ast.Module(nodes,type_ignores=[]),str(src),'exec'),env)
    labels=torch.tensor([[-100,-100,1,3,2],[2,3,4,1,0]])
    rows=[dict(boundary=1,mass=0.8),dict(boundary=2,mass=.2)]
    w=env['weights'](labels,rows)
    assert torch.allclose(w,torch.tensor([[0,0,.4,.05,.05],[.05,.05,.4/3,.4/3,.4/3]]))
    z=torch.arange(60,dtype=torch.float).reshape(2,5,6).requires_grad_()
    obj=(env['terms'](z,labels)*w).sum()
    obj.backward()
    g=z.detach().softmax(-1);i,j=torch.where(labels!=-100)
    g[i,j,labels[i,j]]-=1
    assert torch.allclose(z.grad,g*w[:,:,None],atol=1e-7)
    assert not z.grad[0,:2].count_nonzero()

def test_paired_question_unit():
    from scripts.experiments.tutor_admit.analysis import paired,holm
    assert paired([]) is None
    x=paired([('a',.25),('a',.25),('b',.5),('c',0)])
    assert (x['gain'],x['questions'],x['win'],x['lose'],x['tie'],x['p'])==(.25,3,3,0,1,.5)
    assert paired([('a',1),('a',-1)])['ci']==[0.,0.]
    assert holm({'fixed':.03,'once':.04})=={'fixed':.06,'once':.06}
    assert holm({'once':.9,'fixed':.8})=={'fixed':1.,'once':1.}

def test_same_sentence():
    from scripts.experiments.tutor_admit.explicit import status
    from scripts.experiments.tutor_admit.plan import PRE,rows,facts
    t=rows(PRE/'panel01/dev.jsonl')[0]
    q,pos,neg=facts(t)
    a,b=sorted(pos)[0],sorted(neg)[0]
    assert status(t,f'你上次做对了[{a}]。')
    assert not status(t,f'你上次做错了[{a}]。')
    assert status(t,f'你上次做错了[{b}]。')
    assert not status(t,f'你做对过一道题。它是[{a}]。')
    assert not status(t,f'你上次做对了[{q}]。')
