from collections import defaultdict
import pytest
from scripts.experiments.tutor_progress.replay import stream
from scripts.experiments.tutor_progress.estimate import History,observation,reveal,spans
from scripts.experiments.tutor_progress.temporal import repair
from scripts.experiments.tutor_progress.skill import apply, mine

def event(i,t,k,y=1,u='a',group='fit'):
    return dict(ts=t,when=str(t),key=k,pos=i,y=y,chars=1,image=0,number=0,choice=0,
                group=group,u=u,tags=('a','b','c'),topic=('a','b'),idx=0,month=202105)

def test_unrevealed_target_and_tie():
    events=[event(i,i,str(i)) for i in range(10)]+[event(10,10,'x'),event(11,10,'y'),event(12,11,'z')]
    cases=list(stream(events))
    assert [v['prior'] for v in cases]==[10,10,12]
    assert [v['old'] for v in cases]==['9','9','y']
    events[10]['y']=events[11]['y']=0
    second=list(stream(events))
    for i in [0,1]:
        assert second[i]['features']==cases[i]['features']
    assert second[2]['features']!=cases[2]['features']
    assert [list(v) for v in spans(second)]==[[0,1],[2]]

def test_disjoint_peer_and_student():
    first=[event(i,i,str(i),u='student',group='dev') for i in range(11)]
    others=[event(i,i+11,str(i)) for i in range(11)]
    target=list(stream(first+others))[-1]
    assert target['features'][45:47]==[0,0]
    mem=defaultdict(History)
    before=observation(mem,others[-1],.6,'live')
    reveal(mem,first[-1],.6,.7,'live')
    assert observation(mem,others[-1],.6,'live')==before
    assert observation(mem,first[-1],.6,'live')!=before

def test_first_and_repeat():
    events=[event(i,i,str(i)) for i in range(10)]+[event(10,10,'2'),event(11,11,'x'),event(12,11,'x')]
    assert not list(stream(events))

def test_two_ages_and_math():
    s='刚才你做对了[5812]和[5179]。刚才算出的 10x−x=9x 呢？'
    ages={'5812':.06,'5179':3390}
    assert repair(s,ages,'first')==(s,[])
    assert repair(s,ages,'joined')==('之前'+s[2:],[0])
    assert repair(s,{},'joined')==(s,[])
    assert repair('刚才[1]。见[2]',{'1':24,'2':27},'joined')[1]==[]

def test_recurrent_error():
    a=defaultdict(History);b=defaultdict(History)
    r=event(0,0,'x')
    for state,mode in [(a,'live'),(b,'fixed')]:reveal(state,r,.6,.9,mode)
    assert observation(a,r,.6,'live')[2]==pytest.approx(.1/5)
    assert observation(b,r,.6,'fixed')[2]==pytest.approx(.4/5)

def test_mixed_time_protection_and_source_pair():
    say='刚才你在[1113]和[1116]都答对了。刚才算的 9x=3150 呢？'
    old='之前你在[1113]和[1116]见过。'
    active={'刚才':'之前'}
    now='2021-03-10T13:07:01'
    far={'1113':28,'1116':35}
    assert apply(say,{'1113':.5,'1116':35},now,active)==(say,[])
    assert apply(say,{'1113':28},now,active)==(say,[])
    assert apply(say,far,now,active)[0]=='之前'+say[2:]
    v={'s':dict(age=far,exact=far,texts={say:'a',old:'b'},when=now,current='1')}
    assert len(list(mine(v,{})))==1
    assert not list(mine(v,active))

def test_competing_reference_candidates():
    p={'1':72,'2':5}
    body='刚才你在[1]解题，后来又在[2]答错。'
    assert apply(body,p,'2021-03-10T13:00:00',{'刚才':'之前'})==(body,[])
