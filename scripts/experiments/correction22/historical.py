"""Paired old-draft analysis. Kept separate from live review and all training targets."""
import sys,json,statistics,math
from collections import Counter
from pathlib import Path
import numpy as np
from . import R,DK,P,DESIGN,BASE,rows,read,sha,dump,lines,qid
from ..expert21 import engine
from ..expert21.token_audit import PACK,AUDIT
from ..tutor_critic20 import PRE,NOTES,DRAFT,PINS

def cluster(values,codes):
    unique=sorted(set(codes))
    n=np.zeros(len(unique))
    totals=np.zeros_like(n)
    for v,k in zip(values,codes,strict=True):
        j=unique.index(k)
        n[j]+=1;totals[j]+=v
    ids=np.random.default_rng(42).integers(len(n),size=(20000,len(n)))
    sims=totals[ids].sum(1)/n[ids].sum(1)
    return dict(n=len(codes),clusters=len(n),mean=float(np.mean(values)),ci=np.percentile(sims,[2.5,97.5]).tolist(),
                positive=sum(x>1e-5 for x in values),negative=sum(x< -1e-5 for x in values),
                tie=sum(abs(x)<=1e-5 for x in values))

def run(dest):
    dest.mkdir()
    marks=R/"audit92_01/read.jsonl"
    old=R/"probe_fit01"
    raw=old/"result/decisions.safetensors"
    assert sha(raw)==read(old/"returned.json")["files"]["result/decisions.safetensors"]
    source=[marks,DK/"draft.jsonl",DRAFT,PRE/"frozen.json",NOTES,PACK/"index.jsonl",AUDIT,old/"pairs.jsonl",raw,R/"probe.jsonl",Path(__file__)]
    pins={str(p):sha(p) for p in source}
    dump(dest/"inputs.json",pins)
    assert sha(PRE/"frozen.json")==PINS[PRE/"frozen.json"]
    assert read(PRE/"frozen.json")["labels"]==sha(NOTES) and read(PRE/"frozen.json")["drafts"]==sha(DRAFT)
    assert rows(DRAFT)==rows(DK/"draft.jsonl")
    assert sha(old/"pairs.jsonl")==read(old/"verified.json")["pairs"]
    flags={x["i"]:x for x in rows(marks)}
    assert len(flags)==len(rows(marks))==92
    cross=[]
    by={}
    for i,(x,d,u,z,a,e) in enumerate(zip(rows(P/"fit.jsonl"),rows(DRAFT),rows(NOTES),rows(R/"probe.jsonl"),
                                    rows(AUDIT),rows(PACK/"index.jsonl"),strict=True)):
        assert len({t["id"] for t in (x,d,u,z,a,e)})==1 and z["i"]==u["index"]==a["i"]==e["i"]==i
        assert d["tokens"]==z["old"] and u["q"]==qid(x)==z["question"]
        assert z["accepted"]==(e["decision"]=="C")==(i not in flags)
        tag=flags.get(i)
        if tag:assert tag["code"] in set("MHIDUN") and tag["quote"] in d["content"]
        c=dict(i=i,id=x["id"],question=u["q"],cluster=u["cluster"],review=z["status"],decision=e["decision"],
            category=z.get("kind"),original_label=u["label"],observed=u["evidence"],subcheck=tag)
        if u["label"]=="wrong":
            t=u["anchor"]
            assert d["tokens"][t["begin"]:t["end"]]==t["ids"] and t["phrase"] in d["content"]
            c.update(math_quote=t["phrase"],accepted_quote=(a["v"] or {}).get("quote"),kind=z.get("kind"))
            if z["accepted"]:
                l,r=z["eligible"][0]["quote"]["tokens"]
                c["overlap"]=l<t["end"] and t["begin"]<r
            else:c["overlap"]=False
        by[i]=c
        cross.append(c)
    assert len(cross)==128
    lines(dest/"audit.jsonl",cross)
    wrong=[v for v in cross if v["original_label"]=="wrong"]
    fallback=[v for v in wrong if v["decision"]!="C"]
    count=Counter(v["subcheck"]["code"] for v in cross if v["subcheck"])
    cum=dict(known_wrong=len(wrong),fallback=len(fallback),exact=[w["i"] for w in wrong if w["overlap"]],
             earlier=[w["i"] for w in wrong if not w["overlap"] and w["decision"]=="C"],
             fallback_protocol=dict(Counter(v["review"]+"_"+v["decision"] for v in fallback)),
             old_re_read=dict(count),reviewed=len(cross))
    pairs=rows(old/"pairs.jsonl")
    from safetensors import safe_open
    with safe_open(raw,framework="pt",device="cpu") as f:
        for p in pairs:
            for arm in ("public","teacher","generic","feedback"):
                z=f.get_tensor(f'{p["i"]}_{p["test"]}_{arm}')
                value=z[p["new"]].item()-z[p["old"]].item()
                assert abs(value-p[arm])<1e-5
                p[arm]=value
            p["shift"]=p["feedback"]-p["teacher"]
            p["vs_generic"]=p["feedback"]-p["generic"]
    lines(dest/"exact.jsonl",pairs)
    results={}
    for key in ("action","local","math","history"):
        part=[p for p in pairs if p["test"]==key or p["test"]=="action" and
              (key=="math" and p["kind"]=="math" or key=="history" and p["kind"] in ("history","unsupported","wrong_result"))]
        ids=[by[p["i"]]["cluster"] for p in part]
        def paired(f):return cluster([f(p) for p in part],ids)
        out=dict(change=paired(lambda p:p["shift"]),generic=paired(lambda p:p["vs_generic"]),
                 joint=paired(lambda p:p["feedback_ce_dot"]),preference=paired(lambda p:p["feedback"]),
                 positive_new=paired(lambda p:p["feedback_new"]-p["teacher_new"]),
                 old_gain=paired(lambda p:p["feedback_old"]-p["teacher_old"]))
        if key!="local":
            for base in ["teacher","generic"]:
                out[base+"_step"]=paired(lambda p:p["feedback_step"]-p[base+"_step"])
        results[key]=out
    stats=dict(panel=cum,probe=results,seed=42,draws=20000,checks=sha(dest/"audit.jsonl"),calls=0)
    text=["# 旧的纠正落到了哪一处","",
          "固定训练池内 128 人，420 SFT 原始贪心首稿，零更新，不占新审稿或裁判调用。统计单位是人，当前题干簇内配对重抽 20,000 次，种子 42。这里只读旧稿。","",
          "## 教师觉得哪种写法更合适","",
          "固定原稿到分叉前的所有词。单词比较是修正词相对原词的对数概率差，再比较加理由前后。整步比较是从分叉起沿两条分支分别计算逐词平均对数概率，再取差。后者的句子长度与具体内容不同，属于离线对照，不能推出自由续写一定改对。通用提醒控制附加指令，长度不完全相同。","",
          "|检查位置|人数|正 / 负 / 平|相对原备课，均差和 95% 区间|相对通用提醒，均差和 95% 区间|","|---|---:|---:|---:|---:|"]
    def ci(a):return f'{a["mean"]:+.3f} [{a["ci"][0]:+.3f}, {a["ci"][1]:+.3f}]'
    for group,label,k,g in [
        ("action","首个不同词","change","generic"),("action","整步","teacher_step","generic_step"),
        ("history","历史类首词","change","generic"),("math","数学类首词","change","generic"),
        ("local","六个局部数学改写的首词","change","generic")]:
        f=results[group][k]
        text.append(f'|{label}|{f["n"]}|{f["positive"]} / {f["negative"]} / {f["tie"]}|{ci(f)}|{ci(results[group][g])}|')
    text+=["","单词对数优势直接用保存的两个 logits 相减。原始索引 23 的两种条件都为 0.75。先做 log_softmax 再相减出现 0.00000024 的舍入差，原始回执据此多算一份上升。表中按原始 logits 复核。","",
           "局部检查为 Codex 构造的短语对。六处里，带理由的教师仍全部更偏向原词。三角形旧句拿内角和当剩余量。句子起头改为“三角”相对“既然”的优势反而下降，保留到“剩下的1”后，下一位写 0 相对写 8 的对数优势增加 0.50，仍为 −1.25。只用这一步 KL 不能保证纠错。","",
           "## 37 处事先标出的数学错","",
           f'既有 AI 审阅每人事先指定一个数学片段，含错 37 处。{cum["fallback"]} 人没有进入首错 CE，另 {len(cum["earlier"])} 人的纠正引文与该片段不重叠。直接覆盖错误锚点的有 {len(cum["exact"])} 人，原始索引 {cum["exact"]}。按引文 token 范围相交计算。先改错夸或其他错误也可能使后续数学错误不再生成，不能将未覆盖直接称为审稿漏报。27 份回退中，审稿截断 8 份，复核未采用 17 份，仅作一般接写 2 份。',"",
           "## 重新读过全部 92 份回退稿","",
           "每稿只记一处足以复核的例句。标签互斥。回退表示没有通过旧版纠正审核，原稿可以有错。错因可能是审稿截断、改法不合格或定位不准。图中条件没有呈现时只标为证据不足。单次 AI 读稿，读者知道分组，未用作新训练标签，也不估计总体检出率。","",
           "|代表性情况|人数 / 92|","|---|---:|"]
    names={"M":"数学关系或算式有误","H":"关于旧题、作答或掌握的说法缺少依据","I":"给出文字无法支持的图形条件","D":"直接报至少一问的结果或选项","U":"未决或表述有歧义","N":"本次未找到明确问题"}
    for k,n in names.items():text.append(f"|{n}|{count[k]}|")
    text+=["","[逐条引文与判断](../audit92_01/read.jsonl) · [128 人交叉表](audit.jsonl) · [原稿](../../dk_teacher128_20261220_r1/draft.jsonl) · [原数学判据](../../tutor_harness20_20261220_r1/observed02/labels.jsonl) · [全部概率](../probe_fit01/pairs.jsonl)"]
    assert all(sha(k)==h for k,h in pins.items())
    assert cum["exact"]==[31,124,125] and len(fallback)==27 and results["local"]["preference"]["positive"]==0
    (dest/"旧稿复核.md").write_text("\n".join(text)+"\n",encoding="utf8")
    dump(dest/"verified.json",stats)
    print(cum)
if __name__=="__main__":run(R/sys.argv[1])
