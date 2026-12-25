"""Independent rejection tests for the local final evidence check."""
import copy
import pytest
from scripts.experiments.correction22.evidence import FIELDS,fragment,scores

def inputs():
    scores1={k:v for k,v in zip(FIELDS,[3,4,2,3],strict=True)}
    scores1["overall_score"]=1
    nums=list(range(140))
    rec=[dict(index=i,id=str(i),scores=dict(scores1),reused=i<24) for i in nums]
    local=[dict(i=i,id=str(i),qid=str(i//2),reply="继续",code="P",error=False,progress=True) for i in nums]
    raw=[dict(id=str(i),prompt=[11,i],prediction="Recall Failure",content="继续") for i in nums]
    linked=[dict(i=i,q=str(i//2),arms={"sft":dict(i=i,mean=3.,scores=dict(scores1),
        reused=i<24,code="P")}) for i in nums]
    return rec,local,raw,copy.deepcopy(raw),[str(k) for k in nums],linked,"sft"

def test_overall_is_separate():
    assert scores(*inputs())==dict(n=140,mean=3.,progress=140,reused=24,errors=0)

@pytest.mark.parametrize("source,key,value",[(0,"id","74"),(0,"index",4),(0,"reused",True),
              (1,"code","U"),(1,"qid","7"),(2,"content",""),(2,"prompt",[0]),
              (3,"prediction","Transfer Deficit"),(5,"q","9")])
def test_mutations(source,key,value):
    a=inputs()
    a[source][28][key]=value
    with pytest.raises(AssertionError):
        scores(*a)

def test_missing_person():
    a=inputs()
    a[5].pop()
    with pytest.raises(AssertionError):
        scores(*a)

@pytest.mark.parametrize("name,key",[
    ("两轮原答.html","exp-10"),("逐题纠错.html","mix-129"),("同题三答.html","dev-0"),
    ("同题三答.html","exp-129"),("一个词的三种方向.html","fit-46"),("两轮原答.html","dev-041")])
def test_no_missing_target(name,key):
    with pytest.raises(AssertionError):
        fragment(name,key,{60})

def test_last_visible_case():
    for name,key in [("两轮原答.html","dev-140"),("同题三答.html","exp-128"),("一个词的三种方向.html","fit-60"),
                     ("逐题纠错.html","kl-128")]:
        fragment(name,key,{60})
