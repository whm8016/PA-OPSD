import copy,math
import pytest
from scripts.experiments.tutor_word20.panel import roster,split_pair
from scripts.experiments.tutor_word20.gpu import split,fixed
from scripts.experiments.tutor_word20.score import unpack,summarize,at

@pytest.fixture(scope="module")
def cases():
    return roster()

def fake(x,i):
    z=dict(id=x["id"],parts=[])
    for p in split(x):
        part=dict(id=x["id"],checked=i==0,single_max_relative_difference=0. if i==0 else None,results=[])
        for g,j,prompt,q in fixed.jobs(p):
            positive=(q["num"]==x["nums"][0])==(g=="orig")
            v=-.2 if (q["answer"]=="yes")==positive else -2.
            logp=[v]*len(q["target"])
            part["results"].append(dict(group=g,index=j,logp=logp,p=math.exp(math.fsum(logp))))
        z["parts"].append(part)
    return z

def test_equal_and_unequal_token_shapes(cases):
    assert split_pair([1,2,3,5],[1,2,4])==([1,2],[3,5],[4])
    for x in cases:
        assert len(x["orig"]["prompt"])==len(x["swap"]["prompt"])
        assert sum(i!=j for i,j in zip(x["orig"]["prompt"],x["swap"]["prompt"]))==6
        for n,p in zip([16,8],split(x),strict=True):
            seq,starts,left=fixed.prepare(p,151645)
            assert len(seq)==n
            for ids,k,(g,j,prompt,q) in zip(seq,starts,fixed.jobs(p),strict=True):
                assert k==len(prompt+q["pre"])-1
                assert ids[:k+1]==prompt+q["pre"]
                assert ids[k+1:k+len(q["target"])]==q["target"][:-1]
                assert 0<=k-left and k+len(q["target"])<=len(ids)

def test_score_matches_known_order(cases):
    s=[unpack(x,fake(x,i),i) for i,x in enumerate(cases)]
    for k,x in summarize(s,False).items():
        assert x["strict"]==x["same_id"]==x["ranked"]==85
        assert x["correct"]==340 and x["interval"]==[1.,1.]
    assert at([10,2,2,10])["ranked"]==1 and at([10,2,2,10])["strict"]==0
    assert at([0,-1,-1,2])["strict"]==0 and at([0,-1,-1,2])["ties"]==1

def test_never_drop_or_reorder(cases):
    x=cases[0]
    for mut in ("drop","extra","split","wrong","nan","group","id"):
        a=fake(x,0)
        z=a["parts"][0]["results"]
        if mut=="drop":z.pop()
        if mut=="extra":z.append(z[0])
        if mut=="split":z[0]["logp"].pop()
        if mut=="wrong":z[0]["p"]+=.01
        if mut=="nan":z[0]["logp"][0]=float("nan")
        if mut=="group":z[0]["group"]="swap"
        if mut=="id":a["id"]="x"
        with pytest.raises((AssertionError,StopIteration)):
            unpack(x,a,0)
