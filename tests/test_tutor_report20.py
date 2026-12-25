import numpy as np
import pytest
from scripts.experiments.tutor_loss20.grade import arrange,KEYS
from scripts.experiments.tutor_loss20.report import matrix,describe,contrast,summarize
from scripts.experiments.tutor_loss20 import DEV,rows

def sample(*numbers):
    return {"scores": dict(zip(KEYS,numbers,strict=True)) if numbers else None}

def test_official_dimensions():
    result=matrix([sample(1,2,3,4,5),sample()])
    assert result[0].tolist()==[2.5,1.,2.,3.,4.,5.] and np.isnan(result[1]).all()
    info=describe(result)
    assert info["n"]==2 and info["valid"]==1 and info["missing"]==1
    assert info["mean"]["mean4"]==2.5 and info["bounds"]["mean4"]==[1.75,3.75]
    with pytest.raises(AssertionError):
        matrix([sample(0,2,2,2,2)])

def test_paired_all_denominator():
    hi=sample(5,5,5,5,1)
    lo=sample(1,1,1,1,5)
    a=matrix([hi,lo,lo,hi])
    b=matrix([lo,lo,hi,sample()])
    out=contrast(a,b,["a","a","b","c"])
    assert out["mean4"]==dict(n=4,compared=3,mean=0.,all_bounds=[0.,1.],ci=None,win=1,tie=1,loss=1)
    assert out["overall_score"]["all_bounds"]==[-1.,0.]
    assert describe(matrix([sample(),sample()]))["bounds"]["mean4"]==[1.,5.]
    assert contrast(a,a,["a","a","b","c"])["mean4"]["ci"]==[0.,0.]

def test_dev_question_count_and_contrast():
    d=rows(DEV)
    a=matrix([sample(3,3,3,3,4)]*140)
    r=summarize(d,{"b0":a,"b1":a+1})
    assert r["all"]["questions"]==92 and r["text"]["n"]==86 and r["placeholder"]["n"]==54
    assert r["all"]["pairs"]["b1-b0"]["mean4"]["ci"]==[1.,1.]

def test_no_reuse_without_id_and_prompt():
    vals={a:[dict(id=str(i),slot=f"{a}_{i:03d}",gold="g",key="equal" if i==0 else a) for i in range(140)]
          for a in ("b0","b1")}
    job,dup=arrange(vals,{("2","b0"):{"source":"v"}})
    assert len(job)==278 and len(dup)==2
    assert dup["b0_002"]==dict(source="v")
    assert sum(j["id"]=="0" for j in job)==1
    assert arrange(vals,{("2","b0"):{"source":"v"}})==(job,dup)
    vals["b0"][139]["id"]="x"
    with pytest.raises(AssertionError):
        arrange(vals,{})
