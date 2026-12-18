import numpy as np
from scripts.experiments.tutor_switch.fit import knowledge,quality,pick,solve,audit,select,vec
from scripts.experiments.tutor_switch.score import expand

def test_same_reply_earliest_slot():
    from scripts.experiments.tutor_switch.fit import canonical
    slots=canonical([{'text':s} for s in ['foo','x','y','x']])
    z=np.array([0.,.1,-.1,.1+1e-15])
    assert pick(z[slots],[1,2,3])==1

def test_integral_and_no_self_benefit():
    k=np.array([[1.,.2],[.2,1.]])
    value=knowledge(np.zeros(2),k,np.array([[False,True],[True,False]]))
    assert np.allclose(value,.2/np.sqrt(1.25)/np.sqrt(2*np.pi))
    assert not knowledge(np.zeros(2),k,np.zeros((2,2),bool)).any()
    z=np.random.default_rng(42).normal(size=100000)
    pred=knowledge(np.array([1.,.09]),k,np.array([[False,True],[True,False]]))
    assert abs(np.maximum(.09+.2/np.sqrt(1.25)*z,0.).mean()-.09-pred[0])<.002

def test_selection_is_person_distinct():
    assert select(range(6),np.array([0.,3.,1.,8.,2.,4.]),3)==[3,5,1]

def test_fit_matches_primal_solution():
    x=np.array([[2.,1.],[0.,1.],[0.,3.]])
    old=np.array([0.,.1,-.03]);y=np.array([0.,1.]);i=[0,2]
    mean,cov,alpha=solve(x@x.T,i,y,old)
    w=np.linalg.solve(x[i].T@x[i]+.25*np.eye(2),x[i].T@(y-old[i]))
    assert np.allclose(x@w+old,mean) and np.linalg.eigvalsh(cov).min()>-1e-9
    assert audit(x,i,old,y,alpha)['weight']>0

def test_strict_citations():
    import json
    n=lambda q,r:f'[{q}]\n时间: 2020-01-02T12:23:00\n结果: {r}'
    p='当前题\n[5]\n时间: 2021-01-02T12:23:00\n学情记录\n'+json.dumps({'可引用历史':[n(3,'正确'),n(3,'错误'),n(4,'正确')]})
    assert quality(p,'[3]')['ok']==0 and quality(p,'[3]')['conflict']==1
    assert quality(p,'[5][4]')['ok']==1
    assert quality(p,'[5]')['ok']==0 and quality(p,'[9]')['outside']==1

def test_retain_or_switch():
    x=np.array([0.,.1,-.3])
    assert pick(x,[0,1])==1 and pick(x,[0,1],np.array([0.,.2,.3]))==0
    assert pick(x,[])==0 and pick(x,[2])==2
    assert pick(np.zeros(3),[0,1])==0

def test_low_scoring_step_receives_more_mass():
    a,r,z=vec(np.eye(2),np.array([1.,-1.]))
    assert a[1]>a[0] and np.allclose(a.sum(),1.) and r<.5 and z==-1

def test_expand_preserves_whole_trajectory():
    d=expand({'choice':{'adaptive_%d_3'%s:2 for s in (1216,42,314,2718,2026)}})
    assert list(d)==['adaptive_3'] and len(d['adaptive_3'])==5
