from copy import deepcopy
import numpy as np
from scripts.experiments.education21.records import first,replay
from scripts.experiments.education21.run import mix

def event(j,k,cluster,y,t):
    return dict(j=j,k=k,cluster=cluster,q=str(j),t=t,y=y,kind="填空",image=False,body="甲比乙多三个",
                paths=["列式 > 比较"],leaves=["比较"],cues=["比较"],math={"op":"D","condition":"direct","goal_key":"b"})
def events():
    return [event(i+1,k,c,y,"2021-03-01T00:00:00."+ms) for i,(k,c,y,ms) in enumerate([
        (1,"X",1,"010000"),(2,"Z",0,"110000"),(2,"Z",1,"110000"),(2,"Z",1,"120000"),
        (0,"B",0,"120000"),(3,"C",1,"120001")])]

def test_strict_batch():
    h=events()
    assert [[z["j"] for z in b] for b in first(h)]==[[1],[2,3],[5],[6]]
    assert [[z["j"] for z in b] for b in first(h,2)]==[[1],[5],[6]]
    obs=[f for x,f in replay({"h":h})]
    flipped=[x|dict(y=1-x["y"]) if x["j"]>=2 else x for x in h]
    versus=[f for x,f in replay({"h":flipped})]
    assert obs[:3]==versus[:3] and obs[3:]!=versus[3:]
    assert obs==[f for x,f in replay({"h":[h[0],h[2],h[1],*h[3:]]})]
    assert list(replay({"h":h},2))==list(replay({"h":[h[0],h[4],h[5]]}))

def test_online():
    a=[dict(u=0,t=t,y=y,B=.3,C=.5,E=.9) for t,y in [(0,1),(0,1),(1,0),(2,1)]]
    z=mix(deepcopy(a))
    x=mix([p|{"y":1-p["y"]} if p["t"]>0 else p for p in a])
    assert np.allclose(z[0]["weights"],z[1]["weights"])
    assert np.allclose(z[2]["weights"],np.array([.3,.5,.9])/1.7)
    assert z[2]["I"]==x[2]["I"] and z[3]["I"]!=x[3]["I"] and z[3]["O"]==x[3]["O"]
    assert z[2]["O"]==z[3]["O"] and z[3]["O"]!=z[3]["I"]
