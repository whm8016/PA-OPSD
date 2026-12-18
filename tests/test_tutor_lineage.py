import torch
from scripts.experiments.tutor_lineage.skill import objective,gradcheck,claim,select
from scripts.experiments.tutor_repair.task import rows
from pathlib import Path
D=Path('outputs/pa_opsd/tutor_lineage_20261216_r1/panel01')

def test_natural_reversal():
    a=rows(D/'dev.jsonl')
    for r,positive in [(a[22],False),(a[105],True)]:
        assert claim(r,'你在[3812]题里表现得非常棒！')['ok']==positive
        assert claim(r,'小同学，之前的[3812]你做错了。')['ok']!=positive
        assert claim(r,'小同学，之前的[3812]你做对了。')['ok']==positive
        assert not claim(r,'[3812]是一道旧题')['ok']
        assert not claim(r,'我们先求差。')['ok']

def test_signed():
    z=torch.zeros(2,3,106671,requires_grad=True)
    loc=torch.tensor([1,1])
    y=torch.tensor([[-100,106670,1],[-100,32664,1]])
    loss,ce,gap=objective(z,y,loc,.25)
    loss.backward()
    assert gradcheck(z,y,loc,.25,gap)<1e-6
    assert z.grad[0,1,106670]<0<z.grad[1,1,106670]
    assert z.grad[1,1,32664]<0<z.grad[0,1,32664]
    assert not z.grad[:,0].count_nonzero()
    assert loss>ce

def test_select():
    items=rows(D/'train.jsonl')
    src=[dict(id=v['id'],prompt=v['prompt'],content='') for v in items]
    pairs=rows(D/'train_pairs.jsonl')
    for k in range(3):
        batch=select(items,pairs,src,k)
        assert len({t['current'] for t in batch})==24
        assert sum(len(t['h']) for t in batch)==92
        assert len({t[x] for t in batch for x in ['yes','no']})==48

def test_strict_coverage():
    from scripts.experiments.tutor_lineage.evaluate import evaluate_pairs
    pairs=[dict(current='3816',h='3812',no=1,yes=2)]
    a,b=[dict(i=i,current='3816',ok=True,y=y,h='3812') for i,y in [(1,-1),(2,1)]]
    assert evaluate_pairs(pairs,[a,b])[0]['strict']==1
    a['h']='1123'
    x=evaluate_pairs(pairs,[a,b])[0]
    assert x['loose']==1 and x['strict']==0
    a.update(h='3812',ok=False,y=1)
    x=evaluate_pairs(pairs,[a,b])[0]
    assert x['same_praise']==1 and not x['strict'] and not x['loose']

def test_pair_gap_is_relative():
    z=torch.zeros(2,2,106671)
    y=torch.tensor([[106670,1],[32664,1]])
    z[:,0,32664]=torch.tensor([3.,5.])
    _,_,g=objective(z,y,torch.tensor([0,0]),.25)
    assert g.item()==2
    z[:,0,32664]-=4
    _,_,gg=objective(z,y,torch.tensor([0,0]),.25)
    assert gg.item()==g.item()

def test_matched_ground_truth():
    from scripts.experiments.tutor_lineage.pack import pairs
    from scripts.experiments.tutor_repair.task import facts
    for name,n in [('train',347),('dev',22)]:
        people=rows(D/(name+'.jsonl'))
        matches=rows(D/(name+'_pairs.jsonl'))
        assert pairs(people)==matches and len(matches)==n
        for t in matches:
            assert t['h'] in facts(people[t['no']-1])[2]
            assert t['h'] in facts(people[t['yes']-1])[1]
