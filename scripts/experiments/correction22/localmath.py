"""Exploratory mathematical contrasts on independently inspected old failures.
The replacement is only a local alternative. No such patch or score is given to a learner.
"""
from pathlib import Path
import shutil, sys, re, statistics
from . import R,P,BASE,SRC,UUID,read,rows,lines,sha,hidden,dump
from .panel import with_note,common,bind,get_plan,first_difference
from .launch import run
from .experience import generic
from .compare import bootstrap,summary
from ..expert21 import engine,encode,prompt

PROTOCOL=R/"数学局部复核约定.md"
AUDIT=R/"audit92_01/read.jsonl"

# Class, old phrase, local contrast, neutral diagnostic explanation shown only to the self-teacher.
PAIRS={
    7: ("equation","(14 + x) - (14 + x/10)","(14 + x) - (x/10)",
        "从两次作差中找不变的量。出错的是减数，漏写零时不能再给这个数另加原差。"),
    39: ("role","才是我们要找的“高”","不是我们要找的“高”",
        "先分开题目已给出的边和要找的线段。所求线段的名称不能用另一条已知边代替。"),
    40: ("qualifier","他们俩的球数就一样了","他们俩的球数就相差2个",
        "先区分转交前后的数量。给出玻璃球后，题目仍说明两人的数量相差一些。"),
    49: ("equation","2 + 3 × ( ) - 26","2 + 3 × ( ) - 3 × 26",
        "去括号时要遵守乘法分配律，括号外的因数对括号内的每一项都要起作用。"),
    50: ("role","再乘上5就能得到除数","再乘上5就能得到被除数",
        "商表示两个数之间的倍数关系。先问哪一个数是单位量，乘上商后得到的又是哪一个数。"),
    51: ("quantity","虽然剪的是“两条”线","虽然剪的是“一条”线",
        "区分下刀的次数和剪开后新增的边数。连接两个中点的切口数不等于新边数。"),
    55: ("equation","(2+7+4+a) - (8+1+5)","(2+4+8+5) - (7+a+1)",
        "检验十一的倍数时，按位置交替把数字分成两组，不能把前半段和后半段直接分开。"),
    62: ("role","肯定没有树","肯定没有帐篷",
        "行列提示数只统计题目要求放置的物品，不能据此推断原先种植的东西是否存在。"),
    69: ("role","注意是“边”上的数字","注意是“格子”里的数字",
        "分清图中给出限制的数字写在哪里，和这些数字限制的线段画在哪里。先核对题目文字。"),
    70: ("qualifier","一步步往右上角走","一步步往右或往下走",
        "只按题目允许的两种方向移动，不能反着走。按说明逐步检查起点到终点的路线。"),
    74: ("quantity","商40余30","商4余30",
        "把除数与被除数一起放大时，求商须用放大后的除数，不能仍以原除数作比较。"),
    75: ("role","就是乘了15次","就是有15组",
        "商反映相同份量共有多少份，不能把份数解释成重复做乘法的次数。先区分倍数与连乘。"),
    82: ("quantity","我们把起点看成是0","我们把起点看成是1",
        "标数法记录从起点走到各点的走法数，留在原地不走也算一种走法。别把步数当成走法数。"),
    87: ("qualifier","就是不经过市中心的最短路线总数","就是经过市中心的最短路线总数",
        "把前后两段的路线数相乘时，每条拼成的路线都含有连接两段的那个地点。"),
    90: ("quantity","直到阿呆拿满9颗为止","直到阿呆拿满8颗为止",
        "枚举分配方案时还要为另一个人留糖。检查最后一种分法是否仍满足每人都有的条件。"),
    97: ("equation","被除数 = 除数 × 49。","被除数 = 除数 × 49 + 19。",
        "先检查除法是否有余数。被除数的表达式要同时计入分完的部分和剩下的部分。"),
    98: ("qualifier","所以 B 和 C 都是错误的","所以 B 是错误的",
        "先固定底边再比较高，面积变小与原面积更大的说法一致。核对选项是否互相矛盾。"),
    115: ("equation","被除数比除数多出7","被除数比9个除数多出7",
        "余数是被除数超过完整若干份的部分。比较被除数和除数时，还必须考虑商的大小。"),
    117: ("role","才是我们要找的“高”","不是我们要找的“高”",
        "先分开题目已给出的边和要找的线段。所求线段的名称不能用另一条已知边代替。"),
    120: ("quantity","两个整数部分都是50","两个整数部分都是25",
        "和的整数部分不能直接当作每一个加数的整数部分。回代检查两个加数合计是否合理。"),
    121: ("equation","(x - x/10) = 14","(x - x/10) = 108",
        "被减数不变，原减数和错误减数相差的量，对应前后两次计算结果的差值。")
}

SKIP={
    18:"旧稿先断言图中各角相等，图缺失，无法将具体三角形类别作为确定比较。",
    20:"把边乘边的提示和后续所求面积都要改，无法孤立成一个局部判断。",
    22:"与旧题的整段类比不当，须重写类比。",
    29:"起始数有文字证据，第一行各位置未给图，不能指定第一排的排列。",
    56:"未说明每人和总量，概念从上一步就不清晰，需要重写两句。",
    67:"需同时交代两种整除规则，改连接词无法纠正两条规则。",
    104:"即使算对左式的值，也不能解释为被除数与除数的差。",
    109:"缺图且要加入限定条件，无法仅靠改一个底高名称得到确定断言。"
}

def contrast(old,phrase,patch):
    decode=lambda t:engine().decode(t,skip_special_tokens=False)
    text=decode(old)
    assert text.count(phrase)==1 and "<|" not in patch
    a=text.index(phrase)
    b=a+len(phrase)
    left=next(j for j in range(len(old),-1,-1)
              if text[:a].startswith(decode(old[:j])) and "\ufffd" not in decode(old[:j]))
    right=next(j for j in range(left+1,len(old)+1)
               if decode(old[:j]).startswith(text[:b]) and text.startswith(decode(old[:j])))
    before=decode(old[:left])
    fixed=old[:left]+encode(text[len(before):a]+patch+text[b:len(decode(old[:right]))])
    changed=text[:a]+patch+text[b:]
    assert decode(fixed+old[right:])==changed
    k=first_difference(old,fixed)
    assert k is not None and left<=k<right and old[k]!=fixed[k]
    return dict(k=k,old=old[k],new=fixed[k],retained=decode(old[:k]),before=decode(old[k:k+1]),
                after=decode(fixed[k:k+1]),range=[left,right],raw=phrase,contrast=patch,chars=[a,b])

def make_table():
    plan=get_plan()
    chosen={x["i"]:x for x in rows(AUDIT) if x["code"]=="M"}
    assert set(PAIRS).isdisjoint(SKIP) and set(PAIRS)|set(SKIP)==set(chosen) and len(chosen)==29
    assert sha(AUDIT)==read(R/"mining03/verified.json")["sources"][str(AUDIT)]
    control=generic()
    bank=rows(R/"probe.jsonl");table=[];work=[]
    assert [t["id"] for t in bank]==plan["fit"]
    for x in bank:
        i=x["i"]
        assert (not x["accepted"]) or (i not in chosen)
        t=dict(x,eligible=[])
        if i in PAIRS:
            label,source,patch,reason=PAIRS[i]
            assert chosen[i]["quote"] in source and patch not in reason
            ans=contrast(x["old"],source,patch)
            fb=with_note(x["teacher"],reason)
            tokens=len(prompt(fb))
            val=next((v for v in control.values() if len(prompt(with_note(x["teacher"],v)))==tokens),None)
            assert val is not None,(i,len(encode(reason)),reason)
            generic_m=with_note(x["teacher"],val)
            assert len(prompt(generic_m))==tokens and fb!=generic_m
            t.update(generic=generic_m,feedback=fb)
            t["eligible"]=[dict(name="relation",k=ans["k"],a=[ans["new"]],b=[ans["old"]])]
            table.append(dict(i=i,q=x["question"],image="image_" in x["public"][-1]["content"].split("知识点:")[0],
                quote=chosen[i]["quote"],issue=chosen[i]["why"],kind=label,feedback=reason,control=val,
                n=tokens,will_score=True,**ans))
        elif i in SKIP:
            table.append(dict(i=i,q=x["question"],quote=chosen[i]["quote"],issue=chosen[i]["why"],
                will_score=False,reason=SKIP[i]))
        work.append(t)
    assert len(work)==128 and len(table)==29 and sum(x["will_score"] for x in table)==21
    return work,table

def freeze(tag):
    dest=R/tag
    dest.mkdir()
    work,table=make_table()
    lines(dest/"selected.jsonl",table)
    lines(dest/"data.jsonl",work)
    v=dict(n=len(work),primary=0,math=len(table),cuts=len(PAIRS),skip=SKIP,api=0,steps=0,
        plan=sha(R/"plan.json"),source=sha(AUDIT),protocol=sha(PROTOCOL),script=sha(Path(__file__)),
        tasks=sha(dest/"data.jsonl"),table=sha(dest/"selected.jsonl"),gpu=sha(SRC/"probe_gpu.py"))
    dump(dest/"verified.json",v)
    print("selected",len(table),len(PAIRS))

def locked(tag):
    assert tag.isalnum()
    dest=R/tag
    v=read(dest/"verified.json")
    assert sha(PROTOCOL)==v["protocol"] and sha(AUDIT)==v["source"]
    assert sha(dest/"data.jsonl")==v["tasks"] and sha(dest/"selected.jsonl")==v["table"]
    assert sha(R/"plan.json")==v["plan"] and v["gpu"]==sha(SRC/"probe_gpu.py")
    assert sha(Path(__file__))==v["script"]
    return rows(dest/"data.jsonl"),rows(dest/"selected.jsonl")

def effects(result,work,table):
    scored={x["i"]:x for x in table if x["will_score"]}
    q=[x["question"] for x in work]
    out={}
    for label,items in (("all",result),("text",[v for v in result if not scored[v["i"]]["image"]]),
                        ("image",[v for v in result if scored[v["i"]]["image"]])):
        if not items: continue
        qs=[t["q"] for t in items]
        frame=[x["i"] for x in work if label=="all" or (label=="image")==("image_" in x["public"][-1]["content"].split("知识点:")[0])]
        by={t["i"]:t for t in items}
        def shifts(name):
            real=[x[name] for x in items]
            whole=[by[i][name] if i in by else 0. for i in frame]
            return dict(**summary(real),ci=bootstrap(real,qs),whole_n=len(whole),
                        whole=statistics.mean(whole),whole_ci=bootstrap(whole,[q[i] for i in frame]))
        out[label]=dict(n=len(items),questions=len(set(qs)),feedback_over_generic=shifts("primary"),
            feedback_over_plain=shifts("secondary"),direction=summary(x["kd"] for x in items),
            preferred={k:sum(x[k]>0 for x in items) for k in ("public","teacher","generic","feedback")},
            improved=sum(x["generic"]<=0<x["feedback"] for x in items),
            worsened=sum(x["feedback"]<=0<x["generic"] for x in items))
    return out

def verify(job,source,tasks,table):
    from safetensors import safe_open
    import torch
    torch.set_num_threads(1)
    cfg=read(job/"payload/bind.json")
    res=job/"result"
    done=read(res/"done.json")
    assert (done["n"],done["teacher"],done["steps"],done["gradients"])==(len(tasks),BASE,0,0)
    assert done["deterministic"] and done["vocab"]==152064
    pairs=[];seen=set()
    ref=rows(R/"probe_fit01/result/probabilities.jsonl")
    assert len(ref)==128
    with safe_open(res/"decisions.safetensors",framework="pt",device="cpu") as f:
        for x,y in zip(tasks,rows(res/"probabilities.jsonl"),strict=True):
            i=x["i"]
            assert (i,x["id"])==(y["i"],y["id"])
            assert y["prompts"]=={k:prompt(x[k]) for k in ("public","teacher","generic","feedback") if k in x}
            assert all(y["prompts"][k]==ref[i]["prompts"][k] for k in ("public","teacher"))
            assert abs(ref[i]["anchor_kl"]-y["anchor_kl"])<1e-5 and y["anchor_kl"]>=-1e-5
            for a,b in zip(x["eligible"],y["positions"],strict=True):
                k=a["k"];new,old=a["a"][0],a["b"][0]
                assert (k,new,old,"relation")==(b["k"],b["a"],b["b"],b["name"]) and x["old"][k]==old!=new
                assert len(y["prompts"]["generic"])==len(y["prompts"]["feedback"])
                v=dict(i=i,q=x["question"],k=k,a=new,b=old)
                for arm in ("public","teacher","generic","feedback"):
                    field=b["conditions"][arm]
                    assert field["index"]==len(y["prompts"][arm])+k-1
                    key=f"{i}_relation_{arm}";seen.add(key)
                    z=f.get_tensor(key).double()
                    assert z.shape==(152064,) and z.isfinite().all()
                    v[arm]=float(z[new]-z[old])
                    p=z.softmax(0)
                    assert abs(v[arm]-field["delta"])<1e-4
                    assert abs(float(p[new].log())-field["new"])<1e-4
                    assert abs(float(p[old].log())-field["old"])<1e-4
                    v[arm+"_diff"]=float(p[new]-p[old])
                    v[arm+"_top"]=int(z.argmax())
                v.update(primary=v["feedback"]-v["generic"],secondary=v["feedback"]-v["teacher"],
                         kd=v["feedback_diff"]-v["public_diff"])
                pairs.append(v)
        assert set(f.keys())==seen
    assert len(pairs)==(2 if cfg["smoke"] else 21)
    lines(job/"measured.jsonl",pairs)
    stats={} if cfg["smoke"] else effects(pairs,tasks,table)
    lock=dict(source=source,technical=cfg["smoke"],forward=len(tasks),n=len(pairs),stats=stats,parent=BASE,
              steps=0,fit=0,dev=0,api=0,bind=sha(job/"payload/bind.json"),pairs=sha(job/"measured.jsonl"),
              seconds=done["elapsed"],raw=sha(res/"decisions.safetensors"))
    dump(job/"verified.json",lock)
    print(job.name,len(tasks),len(pairs),stats.get("all"))

def run_probe(tag,source):
    assert re.fullmatch(r"relation_(smoke|fit)[0-9]+",tag)
    sm="_smoke" in tag
    from .data import verify_probe
    verify_probe()
    data,table=locked(source)
    assert (data,table)==make_table()
    tasks=[data[i] for i in (0,7,18,50)] if sm else data
    job=R/tag
    if not job.exists():
        p=common(job)
        boot=(P/"gpu.py").read_text("utf8").split("@torch.inference_mode()")[0]
        (p/"boot.py").write_bytes(boot.encode())
        shutil.copyfile(SRC/"probe_gpu.py",p/"gpu.py")
        lines(p/"probe.jsonl",tasks)
        bind(p,arm="probe",smoke=sm,uuid=UUID,source=source,snapshot=sha(R/source/"verified.json"))
    cfg=read(job/"payload/bind.json")
    assert cfg["source"]==source and cfg["snapshot"]==sha(R/source/"verified.json")
    assert cfg["smoke"]==sm and cfg["sha"]["gpu.py"]==sha(SRC/"probe_gpu.py")
    assert rows(job/"payload/probe.jsonl")==tasks
    if not sm:
        short=R/tag.replace("_fit","_smoke")
        prev=read(short/"payload/bind.json")
        assert prev["uuid"]==UUID and prev["snapshot"]==cfg["snapshot"] and prev["smoke"]
        assert all(cfg["sha"][k]==prev["sha"][k] for k in ("gpu.py","boot.py","code.zip"))
        assert all(sha(short/k)==v for k,v in read(short/"returned.json")["files"].items())
        assert read(short/"verified.json")["forward"]==4
    run(job,3600)
    verify(job,source,tasks,table)

def match(tag):
    folder=R/tag
    assert re.fullmatch(r"relation_fit[0-9]+",tag)
    v=read(folder/"verified.json")
    data,table=locked(v["source"])
    f=folder/"result/decisions.safetensors"
    assert sha(f)==v["raw"]==read(folder/"returned.json")["files"]["result/decisions.safetensors"]
    assert sha(folder/"measured.jsonl")==v["pairs"] and not v["technical"] and v["forward"]==128
    pairs={x["i"]:x for x in rows(folder/"measured.jsonl")}
    assert len(pairs)==21 and set(pairs)==set(PAIRS)
    for i,t in pairs.items():
        e=data[i]["eligible"][0]
        assert t["k"]==e["k"] and t["a"]==e["a"][0] and t["b"]==e["b"][0]
    return pairs,f

if __name__=="__main__":
    hidden()
    op,tag,*args=sys.argv[1:]
    if op=="freeze":freeze(tag)
    elif op=="run":
        for case in args:run_probe(case,tag)
    else:raise ValueError(op)
