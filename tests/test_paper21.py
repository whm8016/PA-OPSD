import importlib, math,sys
from unittest.mock import patch
import torch
import pytest
from scripts.experiments.paper21 import R,P,DK,read,rows,sha
from scripts.experiments.paper21.run import fit_for
from scripts.experiments.paper21.scope import weights,per_token,judgement
from scripts.experiments.paper21.evidence import public_example
from scripts.experiments.tutor_harness20.design import ids,encode
from scripts.experiments.dk_teacher128 import PANEL, MATCH, card
from scripts.experiments.tutor_loss20 import panel
from scripts.experiments.paper21.score import config

def test_fixed():
    p=read(R/'plan.json')
    assert p['fit']==read(PANEL)['fit']
    assert set(p['fit'])<={x['id'] for x in rows(MATCH/'sft420.jsonl')}
    assert not set(p['fit'])&set(p['dev'])
    assert len(p['fit'])==128 and len(p['dev'])==140
    assert p['criteria']==sha(R/'设计.md')
    config()

def test_same_reference_and_public():
    a=fit_for('demo')
    b=fit_for('jointdk')
    for x,y,old in zip(a,b,rows(P/'fit.jsonl'),strict=True):
        for k in ['public','prediction','content','id']:assert x[k]==y[k]
        assert x['public']==old['public'] and x['teacher']==y['teacher']==old['teacher']
        assert x['gold']==ids(x['content'])+[151645] and all(x['keep'])

def test_reference_resolution():
    z=rows(P/'dev.jsonl')[22]
    assert public_example(z,'3812')['record']=='错误'
    assert public_example(z,'3816') is None
    assert public_example(z,'9999999') is None
    assert public_example(z,'3812] [3816') is None

def test_ce():
    with patch.dict(sys.modules,{'original':object()}):
        from scripts.experiments.paper21.train_ce import masked
    s=torch.tensor([[1.,0.,0.],[.2,.1,-.1],[.1,.1,.6]],requires_grad=True)
    y=torch.tensor([0,2,1])
    keep=torch.tensor([0,1,0])
    loss=masked(s,y,keep)
    assert torch.allclose(loss,torch.nn.functional.cross_entropy(s[1:2],y[1:2]))
    loss.backward()
    assert s.grad[1].norm()>0 and s.grad[0].norm()==s.grad[2].norm()==0
    with pytest.raises(AssertionError):masked(s,y,torch.zeros_like(keep))

@pytest.mark.parametrize('good', [True,False])
def test_scope_gradient(good):
    torch.manual_seed(12)
    t=torch.randn(3,7,requires_grad=True)
    s=torch.randn(3,7,requires_grad=True)
    y=torch.tensor([4,0,2])
    v=per_token(s,t,y,good).mean()
    v.backward()
    p=s.softmax(-1)
    d=s.log_softmax(-1)-t.log_softmax(-1)
    expected=p-torch.nn.functional.one_hot(y,7) if good else p*(d-(d*p).sum(1,keepdim=True))
    assert torch.allclose(s.grad,expected/3,atol=1e-6) and t.grad is None

@pytest.mark.parametrize('flags',[[True]*3,[False]*3,[True,True,False],[True,False,False]])
def test_scope_direction(flags):
    w=weights(flags,[1.,3.,4.],[1.,3.,4.],True)
    u=weights(flags,[1.,3.,4.],[1.,3.,4.],False)
    for flag in set(flags):
        sub=[v for f,v in zip(flags,w) if f==flag]
        assert abs(sum(sub)-1)<1e-7
        assert sub==sorted(sub,reverse=not flag)
        assert all(t==1/len(sub) for f,t in zip(flags,u) if f==flag)
    assert sum(w)==pytest.approx(len(set(flags)))

def test_scope_card():
    assert ids('A')==[32] and ids('B')==[33]
    for r in fit_for('scope'):
        chat=judgement(r,'测试稿',False)
        assert r['public'][-1]['content'] in chat[-1]['content']
        assert r['teacher'][-1]['content'] not in chat[-1]['content']
        assert len(encode(chat))+192<32768

def test_feedback_location():
    from scripts.experiments.paper21.review import parse
    pts=[dict(n=1,text='先检查这个数。',end=6),dict(n=2,text='然后这个数扩大为原来的六倍。',end=17)]
    assert parse('1|这个数|条件给的是五倍',pts)[0]=='nonunique'
    assert parse('1|原来的六倍|条件给的是五倍',pts)[1][0]['end']==17
    assert parse('2|原来的六倍|条件给的是五倍',pts,True)[0]=='review_limit'
    assert parse('3|原来的六倍|在[123]题里面用过',pts)[0]=='unsupported'
    assert parse('OK',pts)==('ok',[])

def test_explicit_numbers_and_card_only():
    from scripts.experiments.paper21.refs import refs
    assert refs('你在[12]里，编号4135和第1346题、1133号题。','12')==([],['4135','1346','1133'])
    assert refs('编号为1到9的水果堆，第一题有1988个。','12')==([],[])

def test_on_draft_environment():
    from scripts.experiments.paper21.ground import environment
    fit=fit_for('sdpo')
    x=rows(R/'sdpo_smoke02/result/feedback.jsonl')
    assert [[t['source'] for t in environment(r,j['parts'])] for j,r in zip(x,fit)]==[['outside'],[],['factor'],['outside']]
    assert not environment(fit[2],[dict(text='比之前减少了100。',n=1,end=9)])
    assert not environment(fit[2],[dict(text='不应错认相差固定的数。',n=1,end=9)])

def test_optional():
    old=fit_for('jointdk')
    new=fit_for('optional')
    assert sum(x!=y for x,y in zip(old,new))==127
    for x,y in zip(old,new):
        x['teacher'][-1]['content']=x['teacher'][-1]['content'].replace('从中选与本题最相关的一题，准确说出两题共同的数学关系，','')
        assert x==y

def test_paired_fresh_identifiers():
    from scripts.experiments.paper21.rename import build
    data=build()
    assert len(data)==140 and sum(bool(d['rename']) for d in data)==136
    for d in data:
        assert set(d['rename']).isdisjoint(d['rename'].values())
        assert all(len(a)==len(b) for a,b in d['rename'].items())

def test_expert_targets():
    from scripts.experiments.paper21.extension import indices
    oec,first,full=map(fit_for,('oec','first','full'))
    for a,n,z in [('first',36,first),('full',36,full),('oec',50,oec)]:
        assert sum(0 in x['keep'] for x in z)==n
        assert any(0 in z[j]['keep'] for j in indices(a,z))
    assert sum(x['keep']!=y['keep'] for x,y in zip(first,full))==36

def test_blind_replay():
    from scripts.experiments.paper21 import review
    from scripts.experiments.tutor_harness20.design import tokenizer
    from scripts.experiments.feedback21 import live
    with patch.object(live,'review_input',review.review_input),patch.object(live,'parse',review.parse):
        x=fit_for('sdpo')[0]
        old=rows(R/'sdpo_smoke01/result/feedback.jsonl')[0]
        tok=tokenizer()
        phrase=old['parts'][1]['text'].strip()[:10]
        fb=ids('1|'+phrase+'|草稿把两种不同图形混淆了。')+[151645]
        for arm in ('sdpo','rewrite_control','critic'):
            got=live.prepare(tok,x,old['draft'],fb,old['stops'],arm)
            assert got['route']==arm
            assert got['cut']==(0 if arm=='sdpo' else old['parts'][1]['end'])
            assert got['teacher']!=old['base_teacher']
            assert x['public'][-1]['content'] in tok.decode(got['review_prompt'])
            if arm=='rewrite_control':assert '草稿把两种不同图形混淆了' not in tok.decode(got['teacher'])
