"""Separate weighting, model adjustment and duplicate texts on the same students."""
from .association import *
from ..evidence_choice.compare import vector


def estimate(rows, adjusted, equal):
    x = np.array([float(r["match"]) for r in rows])
    y = np.array([vector(r["score"])[4] for r in rows])
    cells = Counter((r["i"], r["match"]) for r in rows)
    w = np.array([1/cells[r["i"],r["match"]] if equal else 1 for r in rows])
    cols = ["i","arm"] if adjusted else ["i"]
    controls = np.array([[float(r[k]==v) for r in rows] for k in cols for v in sorted({z[k] for z in rows})]).T
    sw = np.sqrt(w)
    z = controls*sw[:,None]
    res = x*sw-z@np.linalg.lstsq(z,x*sw,rcond=None)[0]
    assert res@res > 1e-6
    return float(res@(y*sw)/(res@res))


def run(src, out):
    assert __debug__
    out.mkdir()
    s = load(src/"summary.json")
    rows = read(src/"rows.jsonl")
    who = {r["i"] for r in read(src/"complete.jsonl")}
    base = [t for t in rows if t["score"] and t["i"] in who]
    pub = read(PACK/"public.jsonl")
    _, info = bind(pub,load(PACK/"manifest.json"))
    lookup = {(z["id"],z["text"]):z for z in rows}
    full = [dict(lookup[r["id"], r["text"]], arm=r["arm"],score=r["score"]) for r in collect(pub,info["protocol"])
            if (r["id"],r["text"]) in lookup and r["score"] and r["i"] in who]
    stats = {}
    for name, data in [("dedup",base),("all",full)]:
        assert {r["i"] for r in data} == who and all({r["match"] for r in data if r["i"]==i}=={False,True} for i in who)
        work = stats[name] = dict(n=len(data), people=len(who), arms=len(set(r["arm"] for r in data)))
        for same in [True,False]:
            weight="equal" if same else "raw"
            work[weight]=dict(unadjusted=estimate(data,False,same), adjusted=estimate(data,True,same))
        for key in ["qid","arm"]:
            omit = {}
            for v in sorted(set(r[key] for r in data)):
                part = [r for r in data if r[key]!=v]
                both = {r["i"] for r in part if r["match"]} & {r["i"] for r in part if not r["match"]}
                omit[v] = estimate([r for r in part if r["i"] in both],True,True)
            work["omit_"+key] = [min(omit.values()),max(omit.values())]
            write(out/(name+"_"+key+".jsonl"),[dict(drop=v,adjusted=b) for v,b in omit.items()])
        print(name,work)
    assert np.isclose(stats["dedup"]["raw"]["adjusted"],s["adjusted"]["mean"])
    assert np.isclose(stats["dedup"]["equal"]["unadjusted"],s["complete"]["bounds"][0][2])
    stats.update(source=sha(src/"rows.jsonl"), code=sha(Path(__file__)))
    (out/"summary.json").write_text(json.dumps(stats, indent=2),"utf8")


if __name__=="__main__":
    run(*map(Path, sys.argv[1:]))
