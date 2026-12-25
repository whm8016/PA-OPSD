"""Local checks for the LongTutor complete-equation review, never launches the GPU."""
from pathlib import Path
import pytest
import numpy as np
import torch
import torch.nn.functional as F
from scripts.experiments.opd_evolution_research.equation_review import equation as eq, DIR
from scripts.experiments.opd_evolution_research.equation_review.controls import at
from scripts.experiments.opd_evolution_research.equation_review.stats import clustered,delta
from scripts.experiments.opd_evolution_research.equation_review.prepare import render, TOK,Tokenizer
from scripts.experiments.opd_evolution_research.equation_review.common import use, rows
from scripts.experiments.opd_evolution_research.equation_review.panel import cohort

@pytest.mark.parametrize("expr",['15x-10=12x+5','12*x+5=15*x-10','3x=15',' 3 x = 15 ','15=3×x',
  r'\(15 \times x -10 =12x+5\)','2*(x+2)=14','(x-1)/2=2','二十=4x'.replace("二十","20"),'3*(x-1)=12',
  '2x+4=14.0'.replace('14.0','14'),'Ｘ＋Ｘ＝１０'])
def test_solution(expr):
    assert eq.assess(expr,5)['correct']

@pytest.mark.parametrize('expr',['','3x+1=12','x+2=x+2','x+2=x+3','x=5','5=x','x=15/3','5=x=5','3*x=1 5',
  '我的想法是3x=15','3x=15。','((3x=15','3x=15+','3x=15?','(x)*(x)=25','x/x=1','2/0=4','x2=10',
  'x+4=9;','(x+3)2=16','3x=15, x=5','3x=15-','3x=01','x+1=3+3\\nxx','import math','x=__import__("os")','4/2x=10'])
def test_not_accepted(expr):
    assert not eq.assess(expr,5)['correct']
def test_following_lines_do_not_change_first():
    assert eq.assess("3x=15\nx=4",5)['correct']
def test_all_references():
    for r in (DIR/'roles.tsv').read_text('utf8').splitlines():
        q,name,expr=r.split('\t')
        x=eq.root(expr)
        assert x>0 and x.denominator==1 and at(expr,x)==0 and at(expr,x+1)!=0
def test_cluster():
    g=[dict(cluster=1,q=1,y=1)]*4+[dict(cluster=1,q=2,y=0)]+[dict(cluster=2,q=3,y=0)]
    w=clustered(g,lambda t:t['y'])
    assert w['clusters']==2 and w['qs']==3 and w['n']==6 and w['mean']==.25
    assert clustered([],lambda t:1)['mean'] is None
    assert delta(g,lambda t:t['y'],lambda t:1-t['y'])['lose']==2
def test_grad_and_left_pad():
    # Same convention as the GPU path, prompt only indexes are not direct targets.
    lens=[1,3]
    for weights in ([.5,.5],[1,0],[0,1]):
        a=torch.tensor([[[0.4,-1.1],[2.,1.],[3.,1.]],[[.2,-.1],[.7,.1],[1.,-2.]]],requires_grad=True)
        b=torch.tensor([[[.7,-2.1],[1.,2.],[.2,.6]],[[.7,-.6],[.4,.1],[.3,-1.]]])
        mask=torch.tensor([[0,0,1],[1,1,1]],dtype=torch.float32)
        norm=mask/(mask.sum(-1,keepdim=True)*len(lens))
        hard=torch.tensor([[0,0,1],[1,0,1]])
        loss=weights[0]*(norm*F.cross_entropy(a.flatten(0,1),hard.flatten(),reduction='none').view_as(mask)).sum()
        loss+=weights[1]*(norm*(b.softmax(-1)*(b.log_softmax(-1)-a.log_softmax(-1))).sum(-1)).sum()
        loss.backward()
        expected=(a.softmax(-1)-weights[0]*F.one_hot(hard,2)-weights[1]*b.softmax(-1))*norm[...,None]
        torch.testing.assert_close(a.grad,expected,atol=1e-7,rtol=1e-6)
        assert a.grad[0,:2].count_nonzero()==0 and a.grad[0,2].count_nonzero()>0
def test_render_sentinel():
    c=dict(q='-',i=3,u=2,cluster='none',prior_n=2,prior_correct=1,split='fit')
    r=dict(q='-',body='只有题面',role='人数',verified=True,reference='3x+5=4x')
    t=dict(coefficients=[3,5,4,0,0],kind='E',base=5)
    tok=Tokenizer.from_file(str(TOK))
    a=render(tok,c,r,t)
    b=render(tok,c,dict(r,reference='4x+5=5x'),dict(t,base=-998,coefficients=[99,99,0,0,0]))
    assert a['head']['P']==b['head']['P'] and a['msg']==b['msg'] and a['suffix']==b['suffix']
    assert a['head']['M']!=b['head']['M'] and a['head']['W']!=b['head']['W']
def test_protected_split():
    table={q['q']:q for q in rows(use('roles02','samples.jsonl'))}
    cases,clu,split=cohort(table)
    assert cases==rows(use('panel01','samples.jsonl'))
    assert all(len({c['split'] for c in cases if c['u']==u})==1 for u in {c['u'] for c in cases})
    assert len([c for c in cases if c['partition']=='dev' and c['source']=='current'])==29

@pytest.mark.parametrize('ce',[True,False])
def test_actual_loss(ce):
    from scripts.experiments.opd_evolution_research.equation_review.objective import direct
    torch.manual_seed(1218)
    x=torch.randn(2,9,7,requires_grad=True)
    t=torch.randn_like(x,requires_grad=False)
    y=torch.randint(0,7,(2,9))
    m=torch.ones(2,9,dtype=torch.bool)
    m[0,:8]=False
    result=direct(x,y,m,.5,None if ce else t,trace=True)
    copy=x.detach().clone().requires_grad_(True)
    def single(z,t,y):
        if ce:return F.cross_entropy(z,y)
        return F.kl_div(z.log_softmax(-1),t.softmax(-1),reduction='batchmean')
    independent=.25*sum(single(copy[j][m[j]],t[j][m[j]],y[j][m[j]]) for j in range(2))
    independent.backward()
    torch.testing.assert_close(x.grad,copy.grad)
    assert abs(independent.item()-result['weighted'])<1e-6
    assert result['n']==10 and result['masked']==8 and result['direct_nonzero']==10
    assert not x.grad[~m].count_nonzero() and t.grad is None
def test_equal_kl():
    from scripts.experiments.opd_evolution_research.equation_review.objective import direct
    x=torch.tensor([[[1.,3.,-.2]]],requires_grad=True)
    t=direct(x,torch.tensor([[2]]),torch.tensor([[True]]),1.,x.detach().clone())
    assert abs(t['weighted'])<1e-7 and t['norm']<1e-7

def test_rollout_is_prefix_not_final_symbol():
    from scripts.experiments.opd_evolution_research.equation_review.update_check import divergence
    def row(xs):
        return [dict(seed=11,i=[1,2,3],rollout=xs)]
    m=divergence(row([[1,2],[3,4],[5,6,7]]),row([[1,7],[5,4],[5,6]]))
    assert m['different']==3 and m['changed_prefix_or_length']==2 and m['union_positions']==7

def test_step_end_and_eos():
    from scripts.experiments.opd_evolution_research.equation_review.update_check import head
    t=dict(head=dict(P=[23],M=[28,23]),draft=[45,6],suffix=[44,177])
    assert head(t)==[23,45,6,151645,44,177]
    t['draft'].append(151645)
    assert head(t,'M')==[28,23,45,6,151645,44,177]

def test_diagnosis_includes_empty():
    from scripts.experiments.opd_evolution_research.equation_review.diagnosis import met
    labels=list('abcd')
    data=[dict(target='a',prediction='a'),dict(target='a',prediction=None),dict(target='b',prediction='d')]
    t=met(data,labels)
    assert t['n']==3 and t['empty']==1 and t['recall']==[.5,0,None,None] and t['accuracy']==1/3

def test_shifted_roles_only_change_variable():
    from scripts.experiments.opd_evolution_research.equation_review.controls import at
    data=rows(use('roles_shift01','samples.jsonl'))
    assert len(data)==74 and len({t['q'] for t in data})==61
    for t in data:
        assert t['base']!=t['old_value'] and at(t['ref'],t['base'])==0 and at(t['ref'],t['old_value'])!=0

def test_cluster_average_ignores_repeat_counts():
    from scripts.experiments.opd_evolution_research.equation_review.external import cross
    rows0=[dict(i=i,q='a' if i!=2 else 'b',u=i,cluster=i//2,seed=s) for i in range(3) for s in [42,314,2026]]
    d=cross(rows0,lambda t:t['i']<2,lambda t:t['i']==2)
    assert d['mean']==0 and d['n']==9 and d['situations']==3 and d['clusters']==2
    assert d['person']['mean']==pytest.approx(1/3)
    assert d['consensus']['all_down']==1

def test_note_alignment():
    from scripts.experiments.opd_evolution_research.equation_review.selection import enrich
    tok=Tokenizer.from_file(str(TOK))
    for mode in ['screen','fit_one']:
        for x in rows(use('inputs02',mode+'.jsonl')):
            a=enrich(tok,x,dict(ME='把量之间的关系写完整。',MN='逐项通读。'))
            assert all(x['head'][k]==a['head'][k] for k in ['P','M'])
            assert len(a['head']['ME'])==len(a['head']['MN'])
            assert a['suffix']==x['suffix'] and a['gold']==x['gold']

def test_screen_requires_no_new_damage():
    from scripts.experiments.opd_evolution_research.equation_review.selection_check import compare
    def row(i,draft,control,note):
        return dict(cluster=i,q=i,method='greedy',draft=dict(correct=draft),
            values=dict(M=dict(correct=control),ME=dict(correct=note)))
    positive=[row(i,False,False,True) for i in [1,2]]
    assert compare(positive,'M')['eligible']
    assert not compare(positive[:1],'M')['eligible']
    assert not compare(positive+[row(3,True,True,False)],'M')['eligible']

def test_counters_for_loaded_short_batch():
    from scripts.experiments.opd_evolution_research.equation_review.update_check import validate_loss
    from scripts.experiments.opd_evolution_research.equation_review.common import ROOT
    log=rows(ROOT/'update_smoke04/result/updates.jsonl')
    kl=next(z for z in log if z['arm']=='live')
    validate_loss(kl,'kl',kl['rollout'],.5,True)
    with pytest.raises(AssertionError):validate_loss(kl,'kl',kl['rollout'][::-1],.5,True)
