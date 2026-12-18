"""Five classifiers for the same student cannot count as five independent observations."""
import pytest
from scripts.experiments.tutor_drift.panel import ARMS
from scripts.experiments.tutor_replay.math_panel import parse,compare

def test_lock_unique(tmp_path):
    f=tmp_path/'check.txt'
    f.write_text('1 P 实质关系\n','utf8')
    with pytest.raises(AssertionError):parse(f,{1:None,8:None})
    f.write_text('1 E 数量关系不成立\n8 PD 给出了值\n','utf8')
    assert parse(f,{1:{},8:{}})[8][0]=='PD'
    f.write_text('1 E 数量关系不成立\n1 PD 给出了值\n','utf8')
    with pytest.raises(AssertionError):parse(f,{1:{},8:{}})

def test_recovered_groups():
    records=[]
    for k in ARMS:
        for j in [1,2,3]:
            err=int(k=='live' and j==2)
            records.append(dict(arm=k,j=j,q=j//3,error=err,idx=j+10*err,tag='E' if err else 'P',
                useful=1-err,unknown=0,progress=1-err,direct=0,upper=err,cap=0,unfinished=0,length=22,
                correct_only=0,unknown_id=0,empty=0))
    stats=compare(records,ARMS)
    assert stats['pairs']['live-fixed']['matrix']=={'P→P':2,'P→E':1}
    assert stats['pairs']['both-live']['changed']==1
    assert stats['pairs']['both-fixed']['changed']==0
    assert stats['pairs']['both-live']['metrics']['error']['mean']==-1/3
    assert stats['pairs']['both-live']['metrics']['error']['q']==2
