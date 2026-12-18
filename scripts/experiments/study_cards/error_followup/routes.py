"""Static public exercise catalog and blind, fixed-cohort matching audit."""
import json, hashlib, shutil, sys, traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
d = ROOT/"outputs/pa_opsd"
base = d/"error_followup_20261218_r1"
step = d/"step_state_20261218_r1"
sources = [ROOT/"data/longtutor/repo/data/XES3G5M/questions.jsonl",
           ROOT/"data/xes3g5m/official/XES3G5M/metadata/questions.json",
           step/"inventory01/items.jsonl",step/"replica01/items.jsonl",
           step/"algebra02/qmatrix.jsonl",base/"pilot01/samples.jsonl"]
def rows(p):
    return [json.loads(s) for s in p.read_text("utf8").splitlines()]
def save(path,a):
    path.write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding="utf8")
def dump(path,a):
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in a),encoding="utf8")
def unique(values):
    return list(dict.fromkeys(values))

def run(out):
    save(out/"config.json",dict(sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        seed=None,api=0,training=False))
    ref=json.loads(sources[1].read_text("utf8"))
    train={r["q"] for r in rows(sources[2])}
    public={r["q"]:r for r in rows(sources[3])}
    math={r["q"]:r for r in rows(sources[4])}
    assert set(math)<=train<=set(public)
    index={}
    edges=[]
    for x in rows(sources[0]):
        q=str(x["id"])
        a=x["info"]
        assert q not in index and a["concepts"]==ref[q]["kc_routes"] and a["content"]==ref[q]["content"]
        paths=unique(tuple(v.strip() for v in k.split("----")) for k in a["concepts"])
        assert paths and all(len(p)>1 and all(p) for p in paths)
        tags=unique(z for p in paths for z in p[1:])
        if q in public:
            assert tags==public[q]["tags"] and public[q]["raw"].split(": ",1)[1].startswith(a["content"])
        leaves=unique(p[-1] for p in paths)
        scope="训练池可见" if q in train else "仅其余公开组" if q in public else "仅静态题库"
        links=[" > ".join(p) for p in paths]
        for p,k in zip(paths,links):
            edges.append(dict(q=q,scope=scope,root=p[0],leaf=p[-1],path=k))
        index[q]=dict(q=q,scope=scope,kind=a["type"],stem=a["content"],options=a["options"],
            image="image_" in (a["content"]+str(a["options"])),paths=links,leaves=leaves,
            last=tags[-1],is_leaf=tags[-1] in leaves,cluster=public.get(q,{}).get("cluster"),
            math=math.get(q))
    assert len(index)==len(ref)==7652
    def stats(ids):
        data=[index[q] for q in ids]
        return dict(n=len(data),paths=len({b for r in data for b in r["paths"]}),
            edges=sum(len(r["paths"]) for r in data),multi=sum(len(r["paths"])>1 for r in data),
            leaf_count=len({b for r in data for b in r["leaves"]}),multiple_leaves=sum(len(r["leaves"])>1 for r in data),
            nonleaf=sum(not r["is_leaf"] for r in data),images=sum(r["image"] for r in data),
            coded=sum(r["math"] is not None for r in data))
    audit=[]
    for s in rows(sources[5]):
        a=index[s["q"]]
        assert a["last"]==s["tag"] and s["q"] in train
        if "next_q" not in s:continue
        b=index[s["next_q"]]
        assert a["last"]==b["last"] and b["q"] in train and s["t"]<s["next_t"]
        common=sorted(set(a["paths"])&set(b["paths"]))
        audit.append(dict(i=s["i"],q=a["q"],next_i=s["next_i"],next_q=b["q"],tag=s["tag"],
             is_leaf_both=a["is_leaf"] and b["is_leaf"],shared_path=bool(common),
             shared_leaf=bool(set(a["leaves"])&set(b["leaves"])),common=common))
    assert len(audit)==2647
    result=dict(catalog=stats(index),public=stats(public),train=stats(train),
         pairs=len(audit),both_leaf=sum(z["is_leaf_both"] for z in audit),
         any_path=sum(z["shared_path"] for z in audit),any_leaf=sum(z["shared_leaf"] for z in audit))
    dump(out/"items.jsonl",sorted(index.values(),key=lambda r:int(r["q"])))
    dump(out/"edges.jsonl",edges)
    dump(out/"samples.jsonl",audit)
    save(out/"metrics.json",result)
    print(json.dumps(result))
if __name__=="__main__":
    name=sys.argv[1]
    assert name.isidentifier()
    out=base/name
    out.mkdir(exist_ok=False)
    shutil.copyfile(__file__,out/"routes.py")
    save(out/"status.json",dict(status="running"))
    try:
        run(out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Input paths and public prompts reconciled. No model calls.\n",encoding="utf8")
    save(out/"status.json",dict(status="done"))
