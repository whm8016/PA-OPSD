from scripts.experiments.tutor_pivot.audit import *
from scripts.experiments.tutor_pivot.study import gate
import pytest

def test_causal_boundary():
    assert eligible("之前的[106]你做对了。",{"106"},set())
    assert eligible("之前的[106]你做错了。",set(),{"106"})
    for t in ("之前的[106]你做错了。","之前的[106]你做对了","之前的[106]你做对了。在","之前的[106][107]你做对了。","[106]你做对了。你做对了。"):
        assert not eligible(t,{"106"},set())

def test_sources_and_student_weight():
    src,ts=cohort();ev=evidence(src)
    tok=Tokenizer.from_file(str(TOK))
    assert len(ev)==72 and len(ts)==31
    old=select(ev,1,tok);combined=select(ev,3,tok)
    assert old==select([x for x in ev if x['version']==1],3,tok)
    assert old[0]['stem']=='那' and combined[0]['stem']=='在'
    assert combined==select(ev+ev,3,tok)
    assert combined[0]['n']==14

def test_guard():
    a={k:dict(n=31,unclear=1,math=1,history=1,direct=1,assume=4,link_ok=2,**{'pass':3}) for k in ('initial','plain','pooled')}
    assert not gate(a)['candidate']
    a['pooled'].update({'pass':7,'assume':1})
    assert gate(a)['candidate']
    for k,n in [('math',2),('direct',2),('history',2),('unclear',2),('link_ok',1),('pass',6),('assume',2)]:
        old=a['pooled'][k];a['pooled'][k]=n
        assert not gate(a)['candidate']
        a['pooled'][k]=old

def test_prefix_must_match():
    src,_=cohort();tok=Tokenizer.from_file(str(TOK))
    x=rows(A/'read01/result/parent_F.jsonl')[0]
    e=evidence(src)[0];j=e['index'];p=x['tokens'][:j]
    ev=dict(index=j,prefix=p,natural=x['tokens'][j],token=18493,gap=2,probability=0.1,changed=True)
    y=dict(tokens=p+[18493],event=ev)
    assert check_event(src[0],x,y,18493,tok)['changed']
    y['tokens'][0]=0
    with pytest.raises(AssertionError):check_event(src[0],x,y,18493,tok)


def test_location_is_observed_token_not_reencoded():
    from scripts.experiments.tutor_pivot.trace import locate,versions
    b=PRE.parent/'tutor_pivot_20261217_r1'
    loc=locate(b)
    actual={t['i']:x['tokens'] for t,x in zip(cohort()[1],rows(b/'fit01/result/pooled.jsonl'),strict=True)}
    assert sum(x['name']=='follow' for x in loc)==29
    for x in loc:
        assert x['prefix']+[x['token']]==actual[x['i']][:len(x['prefix'])+1]
    weights=versions()
    assert len(weights)==len(set(v['sha'] for v in weights.values()))==11
    assert 'fixed1' not in weights and 'live1' in weights

def test_bootstrap_questions():
    from scripts.experiments.tutor_pivot.trace_audit import bootstrap
    z=bootstrap([('a',1),('a',1),('b',-1)])
    assert z['n']==3 and z['questions']==2 and z['mean']==1/3 and z['ci']==[-1,1]
