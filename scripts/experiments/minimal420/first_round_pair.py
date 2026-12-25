"""Read archived runs from repository root. Pass an unused output directory."""
import csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
p = Path("outputs/pa_opsd")
g = p/"matched420_bupt_20261215_r1"
v = p/"teaching_v4_sft420_20261223_r1"
old, new = g/"panel01/inputs", v/"pack01/v4"
a, b = g/"sft420", v/"train01_formal/result"
config = dict(seed=42, draws=20000, files={}, gpu=False, api=0, updates=0)

def load(f):
    buf = f.read_bytes()
    config["files"][str(f)] = hashlib.sha256(buf).hexdigest()
    return [json.loads(x) for x in buf.splitlines()] if f.suffix == ".jsonl" else json.loads(buf)

def save(name, obj):
    (out/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")

def table(name, records):
    with (out/name).open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)

def align(n,*groups):
    ids=[x["id"] for x in groups[0]]
    assert len(ids)==len(set(ids))==n
    assert all([x["id"] for x in r]==ids for r in groups)

def flags(records):
    return {k:sum(bool(re.search(pat,x["content"])) for x in records)
            for k,pat in {"方括号数字":r"\[\d+\]","刚才或刚刚":"刚才|刚刚","小同学开头":"^小同学"}.items()}

t,u,r = [load(x/"sft420.jsonl") for x in (old,new,p/"live_harness_20261222_r1/pack02/retain")]
align(420,t,u,r)
assert all(x["content"]==y["content"] for x,y in zip(u,r))
table("训练420.csv",[{"行":i,"原稿":x["content"],"实际训练清洗稿":y["content"],"公开输入一致":x["public"]==y["public"],"诊断一致":x["prediction"]==y["prediction"]} for i,(x,y) in enumerate(zip(t,u),1)])
d,e = [load(x/"dev.jsonl") for x in (old,new)]
h,j = [load(x/"generate/responses.jsonl") for x in (a,b)]
s,z=load(g/"paired.jsonl"),load(v/"report01/per_student.jsonl")
align(140,d,e,h,j,s,z)
assert not {x["id"].split("||")[0] for x in d} & {x["id"].split("||")[0] for x in t}
for f in (a,b):
    cfg = load(f/"generate/config.json")
    assert cfg["greedy"] and cfg["max_new_tokens"]==192
    steps = load(f/"steps.jsonl")
    assert len(steps)==105 and all(x["updated"] for x in steps)
    config[str(f)] = cfg
config["judge"]=[load(g/"sft420/evaluation/config.json")["judge"],load(v/"score01/config.json")["model"]]
assert config["judge"]==["deepseek-v4-flash"]*2
save("config.json",config)
records=[]
names = ["历史","策略","连贯","易懂","四维均分"]
for i,(x,y,m,n) in enumerate(zip(h,j,s,z),1):
    assert m["qid"]==n["question"] and y["content"]==n["final"]["content"]
    scores=m["scores"]["sft420"][:5]
    final=[n["final"]["scores"][k] for k in ("history_score","strategy_score","coherence_score","comprehension_score","mean")]
    assert all(sum(k[:4])/4==k[4] for k in (scores,final))
    records.append({"行":i,"题号":m["qid"],"分差":final[-1]-scores[-1],
                    **dict(zip(["原稿组"+q for q in names],scores)), **dict(zip(["清洗V4组"+q for q in names],final)),
                    "原稿组首答":x["content"],"清洗V4组首答":y["content"]})
table("首轮140.csv",records)
diff=np.array([x["分差"] for x in records])
_,ix=np.unique([x["题号"] for x in records],return_inverse=True)
ix=ix.ravel()
counts=np.bincount(ix)
assert len(counts)==92
idx=np.random.default_rng(config["seed"]).integers(len(counts),size=(config["draws"],len(counts)))
boot=np.bincount(ix,weights=diff)[idx].sum(1)/counts[idx].sum(1)
stats={"说明":"首轮整套方案的描述性比较，学情卡和生成批量有变。按当前题整簇重抽，保留人等权。字面命中不等于事实错误。","训练":[flags(t),flags(u)],"首答":[flags(h),flags(j)],
       "未自然结束":[sum(x["tokens"][-1]!=151645 for x in group) for group in (h,j)],
       "平均分":{k:np.mean([x[k] for x in records]) for k in list(records[0])[2:13]},
       "升平降":[int(f.sum()) for f in (diff>0,diff==0,diff<0)],
       "95%":np.quantile(boot,[.025,.975]).tolist(),
       "变化数":{key:{field:sum(x[field]!=y[field] for x,y in zip(m,n)) for field in ("public","prediction")} for key,m,n in (("训练",t,u),("开发",d,e))}}
save("summary.json",stats)
save("status.json",dict(train=420,dev=140,questions=92,paired=140,ok=True))
print(json.dumps(stats,ensure_ascii=False))
