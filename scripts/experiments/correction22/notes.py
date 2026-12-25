"""Store per-proposal reviewer notes before issuing the existing approval command.

Run from the project root with UTF-8 lines of the form '18P reason' on stdin.
No GPU, generation or external calls. Never infer a verdict automatically.
"""
import re,sys
from . import R,read,dump
from .approval import REJECT,judgment

def parse(text):
    picks={}
    for s in text.strip().splitlines():
        m=re.fullmatch(r"(\d+)([A-Z])\s+(.+)",s.strip())
        assert m and m[2] in set(REJECT)|{"Y"} and len(m[3].strip())>=5
        i=int(m[1])
        assert i not in picks
        picks[i]=(m[2],m[3].strip())
    assert picks
    return picks

def save(folder,picks,reviewer):
    assert reviewer.strip() and folder.parent.parent.parent==R
    assert folder.parent.name=="live" and re.fullmatch(r"(mix|kl|ce)_(fit|smoke)\d+",folder.parent.parent.name)
    batch=read(folder/"tasks.json")
    decisions=read(folder/"reviews.json")
    todo={t["i"]:(t,v) for t,v in zip(batch,decisions,strict=True) if judgment(t,v) is None}
    assert set(todo)==set(picks)
    items=[]
    for i,(code,why) in picks.items():
        t,r=todo[i]
        assert r["outcome"]["decision"]=="candidate" and re.fullmatch("[0-9a-f]{64}",r["key"])
        data=dict(i=i,key=r["key"],binding=t["binding"],category=code,rationale=why,
                  reviewer=reviewer,source=folder.parent.parent.name)
        path=R/"rationales"/(r["key"]+".json")
        if path.exists():assert read(path)==data
        else:items.append((path,data))
    (R/"rationales").mkdir(exist_ok=True)
    for path,data in items:dump(path,data)
    return ",".join(f"{i}{picks[i][0]}" for i in sorted(picks))

if __name__=="__main__":
    location=sys.argv[1]
    assert re.fullmatch(r"(mix|ce|kl)_(fit|smoke)\d+/live/\d{2}",location)
    print(save(R/location,parse(sys.stdin.read()),sys.argv[2]))
