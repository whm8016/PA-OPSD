"""Protect equal-context comparisons and the probability direction of a proposed substitution."""
import math
import pytest
from scripts.experiments.grounded42 import word_pair as wp

def fixture(flag='E'):
    u=dict(position=2,kl_length=3,token=7,other=9,flag=flag,incorrect=flag in ('E','F'))
    if flag=='N':u=dict(position=0,flag='N')
    t=wp.tapes(u,dict(i=21,id='local',sample=[5,7,8],prompts={k:[] for k in wp.GROUPS}))
    def measure(p):
        lp=[-1.,math.log(p),-3.]
        return dict(lp=lp,first=3,last=5,token_logit=[z+8 for z in lp],log_z=[8.]*3)
    return u,t,dict(prompt=[2,3,11,12],sample=measure(.23),target=measure(.23 if flag=='N' else .39))


@pytest.mark.parametrize('flag,sign',[('C',-1),('D',-1),('E',1),('F',1)])
def test_direct_and_suffix_dependence_use_same_causal_position(flag,sign):
    u,t,p=fixture(flag)
    p['target']['token_logit'][2]=-1000.
    p['target']['lp'][2]=-1008.
    v=wp.read_pair(u,t,p)
    assert v['index']==4 and v['other']==pytest.approx(.38)
    assert v['margin']==pytest.approx(sign*.16)
    assert v['log_odds']==pytest.approx(math.log(v['correct']/v['wrong']))


def test_no_position_is_retained_for_audit_not_counted_as_a_tie():
    u,t,p=fixture('N')
    assert wp.read_pair(u,t,p) is None
    p['target']['log_z'][2]=9
    with pytest.raises(AssertionError):wp.read_pair(u,t,p)


@pytest.mark.parametrize('key',['log_z','token_logit','lp','first','last','prefix','suffix','position','alt','flag'])
def test_reject_damaged_prefix_or_alignment(key):
    u,t,p=fixture()
    if key in ('first','last'):p['target'][key]+=1
    elif key in ('lp','log_z','token_logit'):p['target'][key][int(key=='log_z')]+=.005
    elif key in ('prefix','suffix','alt'):t['target'][{'prefix':0,'suffix':2,'alt':1}[key]]+=1
    elif key=='position':u['position']-=1
    else:u['incorrect']=False
    with pytest.raises(AssertionError):wp.read_pair(u,t,p)


def test_sums_are_full_vocabulary_not_two_class_softmax():
    u,t,p=fixture()
    p['target']['lp'][1]=math.log(.90)
    p['target']['token_logit'][1]=math.log(.90)+8
    with pytest.raises(AssertionError):wp.read_pair(u,t,p)


def test_direction_and_cluster_ties():
    def row(q,a,b):
        def one(x):return dict(correct=.25+x/2,wrong=.25-x/2,other=.5,margin=x)
        return dict(q=q,clean=one(a),math=one(b),state=one(b))
    d=wp.stats([row('q1',.1,-.1),row('q1',-.2,.2),row('q2',.2,.3),row('q2',0.,-.1)])
    assert d['n']==4 and d['q']==2
    assert d['raw']['math']['positive']==2 and d['raw']['clean']['tied']==1
    assert d['pairs']['math-clean']['flips']==dict(repair=1,**{'break':1},keep_right=1,keep_wrong=0,has_tie=1)
    assert d['pairs']['state-math']['ci']==[0.,0.]
    assert d['pairs']['math-clean']['mean']==pytest.approx(.05)
    assert wp.stats([row('q1',.1,.1)])['pairs']['math-clean']['ci'] is None
    assert wp.stats([])=={'n':0}

def test_all_prespecified_subsets_and_report(tmp_path):
    from scripts.experiments.grounded42.word_result import report
    dataset=[]
    for i,flag in enumerate('C'*27+'D'*50+'E'*7+'F'*9+'N'*35,1):
        # Include a positioned comparison at each example number in the text.
        if i==94:dataset[0]['flag']='N';flag='C'
        if i==95:dataset[1]['flag']='N';flag='C'
        if i==109:dataset[2]['flag']='N';flag='C'
        m=dict(i=i,flag=flag,q=str(i%57),reason='test',depends=flag in 'DF',position=2,
               image=i%2==0,correct='加',wrong='乘',original='加',prior='前',following='后')
        for k in wp.GROUPS:m[k]=dict(correct=.23,wrong=.13,margin=.1,other=.64)
        dataset.append(m)
    groups=wp.summarize(dataset)
    assert groups['CDEF']['n']==93 and groups['CE']['n']==34 and groups['DF']['n']==59
    assert groups['EF']['n']==16 and groups['E']['n']==7
    report(tmp_path,dataset,groups,dict(positions=0,changed=0,mx=0))
    text=(tmp_path/'逐人双词.md').read_text('utf8')
    assert text.count('## 第 ')==128 and text.count('没有可比词')==35
    assert '23.00%' in text and '13.00%' in text and '64.00%' in text
