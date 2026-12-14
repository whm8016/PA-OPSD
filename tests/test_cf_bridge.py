import torch
from scripts.experiments.study_cards.cf_loss import objective,supervised
from scripts.experiments.study_cards.cf_examples import variants,gen

def test_correct_direction_only():
    p=torch.tensor([[3.,0.,1.],[0.,3.,1.],[3.,1.,0.]],requires_grad=True)
    q=torch.tensor([[0.,2.,1.],[0.,4.,1.],[3.,1.,0.]],requires_grad=True)
    x=torch.randn_like(p,requires_grad=True)
    loss,d=objective(x,p,q,0,1)
    assert d['valid'].tolist()==[True,False,False]
    loss.backward()
    assert p.grad is None and q.grad is None
    w=d['weight']
    torch.testing.assert_close(x.grad,(x.softmax(-1)-p.softmax(-1))*w[:,None]/w.sum())
    plain,_=objective(x,p,q,0,1,False)
    torch.testing.assert_close(plain,torch.nn.functional.kl_div(x.log_softmax(-1),p.softmax(-1),reduction='batchmean'))
    same,stats=objective(x,p,p,0,1)
    assert stats['weight'].tolist()==[1.,1.,1.]
    torch.testing.assert_close(plain,same)
def test_supervised():
    x=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
    l,_=supervised(x,[1,0]);l.backward()
    assert x.grad[0,1]<0 and x.grad[1,0]<0
def test_single():
    assert variants("a【c|d】b")['ref']=="acb"
    for k in range(12):
        for j in range(30):
            d=gen(k,j,j%4==3)
            assert d['ref']!=d['foil'] and d['now']!=d['old']
            assert bool(d['old'])!=bool(d['count'])
def test_verified_reference_does_not_leak_gradients():
    x=torch.zeros(3,2,requires_grad=True)
    y=torch.tensor([[3.,0.],[0.,3.],[1.,1.]])
    z=y.flip(-1)
    for a,b,want in [(3.,-2.,True),(-1.,-9.,False),(2.,2.,False),(2.,1.4,False)]:
        c=torch.tensor([a,b],requires_grad=True)
        loss,p=objective(x,y,z,0,1,True,c)
        assert p['valid'].tolist()==[want,want,False]
        assert float(p['weight'][-1])==1.0 and not p['weight'].requires_grad
        loss.backward()
        assert c.grad is None
    ref=objective(x,y,z,0,1,False,torch.tensor([3.,-2.]))[0]
    torch.testing.assert_close(ref,torch.nn.functional.kl_div(x.log_softmax(-1),y.softmax(-1),reduction='batchmean'))

def test_transfer_cross():
    from scripts.experiments.study_cards.cf_transfer import build
    v=build()
    assert len(v)==384 and len({r['id'] for r in v})==384
    assert not {r['old'] for r in v}&{r['now'] for r in v}
    for i in range(0,len(v),4):
        a,b,c,d=v[i:i+4]
        assert a['now']==c['now']!=b['now']==d['now']
        assert a['old']==b['old']!=c['old']==d['old']
        assert a['options']==b['options']==c['options']==d['options']

def test_cf_replay_only_missing_reliable():
    from scripts.experiments.study_cards.cf_replay import correction
    ref=[1,0,1,0]
    for focus,verified,hit,apply in [(True,True,False,True),(True,True,True,False),
                                     (True,False,False,False),(False,True,False,False)]:
        x=torch.randn(4,3,requires_grad=True)
        check=torch.tensor([3.,-2.] if verified else [-1.,-4.],requires_grad=True)
        loss,aux=correction(x,ref,1,check,torch.tensor([hit,False]),focus)
        weights=torch.tensor([1.,3. if apply else 1.,1.,1.])
        torch.testing.assert_close(weights,aux['w'])
        loss.backward()
        err=x.softmax(-1)-torch.nn.functional.one_hot(torch.tensor(ref),3)
        torch.testing.assert_close(x.grad,err*weights[:,None]/weights.sum())
        assert check.grad is None

def test_public_rescore_hides_exactly_one_problem():
    from scripts.experiments.study_cards.cf_rescore import contexts,pick
    m=[dict(role='system',content='教育'),dict(role='user',content='当前错题\n苹果\n学生之前答对的旧题\n香蕉\n教学方法：画图')]
    p,o,n=contexts(m)
    assert m==p
    assert '苹果' in o[1]['content'] and '香蕉' not in o[1]['content']
    assert '苹果' not in n[1]['content'] and '香蕉' in n[1]['content']
    assert all(r[1]['content'].endswith('画图') for r in (p,o,n))
    assert pick(dict(mean_logp=[-1,-2,-3]))==1
    assert pick(dict(mean_logp=[-2,-1,-3]))==-1

def test_rescore_export_traverses_both_groups():
    from pathlib import Path
    from scripts.experiments.study_cards.cf_rescore import export
    records=[]
    for g in ('cf','online'):
        for s in (42,314):
            v=-2.0 if (s==314 and g=='cf') else -1.0
            records.append(dict(id='a',arm=g+'_'+str(s),mean_logp=[0.,v,v]))
    decisions=[]
    export(records,Path('.'),lambda f,r:decisions.append((f.name,r['group'],r['arm'])))
    assert decisions==[('picks.jsonl','cf','cf_314'),('picks.jsonl','online','online_42')]
