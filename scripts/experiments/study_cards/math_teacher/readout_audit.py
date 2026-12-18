"""Recompute held counts from raw generations before presenting grouped tables."""
from collections import Counter
from datetime import datetime
from itertools import combinations
import json,re
from . import ROOT
from .ship import pin
from .view import LABELS
from .deployment_score import PAIRS, SEEDS, name
from .mechanism import TRAIN
from ...tutor_repair.task import rows,read,write,digest,add

def history(msg):
    question,rest=msg.split("学情记录\n")
    identity=lambda s:re.search(r"\[(\d+)\]",s)[1]
    moment=lambda s:datetime.fromisoformat(re.search(r"时间: ([0-9T:\-.]+)",s)[1])
    when=moment(question)
    old=json.loads(rest.split("\n",1)[0])["可引用历史"]
    ts=[moment(v) for v in old]
    assert all(t<when for t in ts) and sorted(ts)==ts
    q=identity(question)
    assert q not in [identity(v) for v in old] and old
    fact={identity(v):int(v.strip().endswith("结果: 正确")) for v in old}
    assert len(fact)==len(old)
    for v in old:assert v.strip().endswith(("结果: 正确","结果: 错误"))
    def skeleton(v):
        return re.sub(r"\s+|\$|question_\d+\-image_\d+","",v.split("]",1)[1].split("知识点:")[0])
    old_bodies={identity(v):skeleton(v) for v in old}
    return q,fact,skeleton(question),old_bodies

def run(out,panel,judge,score,extra):
    receipt=read(pin(score,"receipt.json"))
    assert receipt["proof"]==digest(pin(judge,"complete.jsonl"))
    base=rows(ROOT/"deploy_first01/payload/public.jsonl")
    train=rows(ROOT/"mech_gen1_02/payload/training.jsonl")
    assert train==rows(ROOT/"mech_gen2_01/payload/training.jsonl")
    assert len(base)==52 and len(train)==6
    train_ids={r["i"] for r in train}
    assert train_ids==set(TRAIN)
    persons={t["i"]:t for t in base+train}
    assert len(persons)==58
    refs={s["i"]:s for s in rows(pin(panel,"rows.jsonl"))}
    earlier={};body={};targets={};collisions=[]
    for i,row in persons.items():
        texts=row["public"]
        assert len(texts)==2 and [r["role"] for r in texts]==["system","user"]
        msg=texts[1]["content"]
        q,facts,now,old=history(msg)
        assert row["q"]==q==refs[i]["q"]
        assert facts==refs[i]["results"]
        assert all(word not in msg for word in ("备课检查","复核转送题","只供备课","核过的旧题条件","标准答案","真实诊断"))
        assert not row.get("example") or row["example"] not in msg
        if row.get("teacher"):
            assert row["teacher"][-1]["content"].startswith(msg)
        earlier[i]=facts
        targets[i]=q
        body[i]=old
        add(out/"samples.jsonl",dict(i=i,q=q,train=i in train_ids,old=list(facts),length=len(row["prompt"]),adapted=refs[i]["live3"]))
    held=set(persons)-train_ids
    tr_hist={key for i in train_ids for key in earlier[i]}
    tr_targets={targets[i] for i in train_ids}
    testing={targets[i] for i in held}
    hit=testing&tr_hist
    def drop_tail(stem):return stem.split(r"\square\div")[0]
    for i in held:
        for q,stem in body[i].items():
            for j in train_ids:
                for prev,old in body[j].items():
                    if q!=prev and drop_tail(stem)==drop_tail(old):collisions.append((i,q,j,prev))
    score_data=rows(pin(score,"samples.jsonl"))
    keyed={(s["label"],s["i"]):s for s in score_data}
    assert len(keyed)==884
    blind={t["num"]:t for t in rows(pin(judge,"complete.jsonl"))}
    align=set()
    for name0 in ("deploy_first01","deploy_second01"):
        assert read(pin("verify_"+name0,"verified.json"))["archive"]==digest(pin(name0,"return.tar"))
        for raw in rows(ROOT/name0/"result"/"replies.jsonl"):
            i=raw["i"]
            assert i in held
            k=raw["label"],i
            assert k not in align
            align.add(k)
            scored=keyed[k];human=blind[scored["num"]]
            assert raw["content"]==scored["draft"]==human["draft"]
            assert raw["ended"]==scored["ended"]==human["ended"]
            assert raw["prompt"]==persons[i]["prompt"] and raw["prediction"]==persons[i]["prediction"]
            assert raw["q"]==human["q"]==targets[i] and human["bits"]==scored["bits"]
            assert all(earlier[i].get(t)==v for t,v in human["visible"].items())
    assert align==set(keyed)
    check=read(pin(extra,"results.json"))
    counts=read(pin(score,"summary.json"))
    lines=["# 逐人配对结果","", "训练池内复测。每组均用撤去备课材料后的同一份输入。两代各列最终一步。读者仅按本轮六项合并，官方裁判调用为零。","",
    "## 一人只计一次的配对","", "每行左组相对右组。改好、改差、都过、都未过四列之和等于该组人数。同文是全文逐字一致，与前四列重叠。",""]
    pairs={(s["group"],s["arm"],s["reference"],s["seed"]):s for s in rows(pin(score,"contrasts.jsonl")) if s["metric"]=="pass_all"}
    main={i for i in held if targets[i] not in tr_targets}
    direct={i for i in main if targets[i] not in tr_hist}
    disjoint={i for i in direct if not set(earlier[i]).intersection(tr_hist|tr_targets)}
    without_copy=disjoint-{r[0] for r in collisions}
    narrow=without_copy-{i for i in held if refs[i]["group"]=="first"}
    assert len(main)==46 and len(held-main)==6
    assert len(without_copy)==31 and len(narrow)==8 and {targets[i] for i in narrow}=={"1120"}
    sub={"other":main,"same":held-main,"other_unadapted":{i for i in main if not refs[i]["live3"]},
         "other_adapted":{i for i in main if refs[i]["live3"]},"other_nonparallel":{i for i in main if targets[i]!="2288"}}
    sub.update({q:{i for i in held if targets[i]==q} for q in sorted(testing)})
    totals={}
    for g,people in sub.items():
        title=dict(other="异题",same="同题",other_adapted="参加过起点适配的异题学生",other_unadapted="未参加起点适配的异题学生",other_nonparallel="异题去掉 2288").get(g,"题号 "+g)
        if g=="1101":continue
        lines += [f"### {title}，{len(people)} 人","","|左组|右组|种子|改好|改差|都过|都未过|同文|","|---|---|---:|---:|---:|---:|---:|---:|"]
        for a,b in PAIRS:
            for seed in SEEDS:
                s=pairs[g,a,b,seed]
                status=Counter()
                same=0
                for i in people:
                    x,y=(keyed[name(k,seed),i] for k in (a,b))
                    status[x["bits"]=="111111",y["bits"]=="111111"]+=1
                    same+=x["draft"]==y["draft"]
                c=[status[z] for z in [(True,False),(False,True),(True,True),(False,False)]]+[same]
                assert c==[s[k] for k in ("gain","loss","both","neither","same_text")]
                assert sum(c[:4])==len(people)==s["n"]
                lines.append("|"+"|".join([LABELS[a],LABELS[b],seed,*map(str,c)])+"|")
        lines.append("")
    lines+=["## 六道异题的分项复核","", "均为 46 人中的通过人数。在从严条件下，含预设的回忆问句、给出逆向比例的稿另扣。三项指同时满足整稿数学正确、学生事实有据、完整且未代答。重复对数只在同一道题配对，分母为 202 对。","",
        "|组别|种子|首步|全稿数学|学生事实|旧题联系|可做一步|完整未代答|六项|从严|三项|同文对|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,label in LABELS.items():
        for seed in (("-",) if arm=="base" else SEEDS):
            key=name(arm,seed)
            current={i:keyed[key,i] for i in held}
            n=lambda ids:sum(current[i]["bits"]=="111111" for i in ids)
            val=counts["other"][key]
            assert val["pass_all"]==n(main) and counts["same"][key]["pass_all"]==n(held-main)
            num=[sum(current[i]["bits"][j]=="1" for i in main) for j in range(6)]
            assert num==[val[t] for t in ("first","math_ok","fact_ok","grounded","action_ok","complete")]
            r=check[key]
            assert r["repeat"]["same_q"]==sum(targets[i]==targets[j] for i,j in combinations(main,2))
            totals[key]=dict(direct=n(direct),disjoint=n(disjoint),independent_old=n(without_copy),narrow=n(narrow),public_45_154=current[45]["draft"]==current[154]["draft"],
                overlaps_1102=n(main-direct),no_prior=n(direct&sub["other_unadapted"]))
            lines.append("|"+"|".join([label,seed,*map(str,num),str(n(main)),str(val["strict"]),str(r["partial"]),str(r["repeat"]["same_words"])])+"|")
    finish=dict(api=0,steps=0,earlier=sum(len(v) for v in earlier.values()),persons=len(persons),held=len(held),matched=len(align),
        train=sorted(train_ids),train_history=sorted(tr_hist),train_targets=sorted(tr_targets),test_targets=sorted(testing),
        overlap=sorted(hit),new_topics=sorted(testing-(tr_hist|tr_targets)),no_target=len(direct),no_overlap=len(disjoint),no_prior=len(direct&sub["other_unadapted"]),
        no_parallel_history=len(without_copy),narrow=len(narrow),narrow_ids=sorted(narrow),duplicate_history_id_pairs=sorted({(q,p)for _,q,_,p in collisions}),counts=totals)
    lines+=["","## 补核题号重叠","",f"六人的训练历史里出现过当前题 1102。去掉这三人后还剩 {len(direct)} 人。12 人的可见旧题 2426 与训练历史 2285 在去掉额外的填空算式后题干相同。再去掉这 12 人得到 31 人。最后去掉初期两题只剩 1120 的 8 人。这是补充敏感性分析，不保证所有近重复题均已找出。","",
            f"|训练终点|去掉 1102 /{len(direct)}|43 人中未适配 /{finish['no_prior']}|43 人去掉重复旧题 /31|31 人去初期两题 /8|45 与 154 是否同文|","|---|---:|---:|---:|---:|---|"]
    for k,r in totals.items():
        lines.append(f'|{k}|{r["direct"]}|{r["no_prior"]}|{r["independent_old"]}|{r["narrow"]}|{"是" if r["public_45_154"] else "否"}|')
    (out/"配对表.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    write(out/"checks.json",finish)
    print({k:v for k,v in finish.items() if k!="counts"})
