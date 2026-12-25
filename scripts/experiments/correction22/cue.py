"""Measure a structural cue without repeating either next token, under the frozen KL prefixes.

Run via correction22.start. The inputs are locked before reading any new teacher outputs.
"""
from pathlib import Path
import sys, re, hashlib, math, shutil, ctypes
from . import R, SRC, BASE, read, rows, lines, sha, dump, hidden, desk
from .panel import with_note, get_plan, common, bind
from .replay_math import anchor, support
from .compare import summary, bootstrap
from .edit import decode
from ..expert21 import encode, prompt


STUDY = R/"关系提示约定.md"
SMOKE = (0, 92, 105, 107)
ARMS = ("neutral", "rule", "review")
RULES = {
    2: "注意，a−b 中，a 不动，b 漏写末尾零后变成原值的十分之一，差会增大。",
    7: "a−b 中，a 不动，b 漏写末尾零后变成原值的十分之一，差会增大。",
    11: "注意，等腰三角形的底角相等。先从内角总和中扣掉顶角，然后把剩下的角度平均分给左右两边。请学生想一想再自己尝试下一步。",
    13: "a−b 中，a 不动，b 漏写末尾零后变成原值的十分之一，差会增大。请引导学生自己想一想。",
    18: "若有九十度角，相交成此角的边与其对边名称不同。请核对。",
    23: "除法算式等比例放大时，完整份数不变，剩下的数量与每份大小同步放大。请引导学生自己想一想。",
    26: "每款巧克力均可搭配每款水果糖。请引导学生自己尝试下一步。",
    30: "请先核对。把带余除法中的被除数换成整除部分时，左边的总和也须扣掉同一份余数，才能保持等式成立。请引导学生自己想一想。",
    31: "扣掉多买的部分后，数量正好是另一个人所买数量的两倍。请学生说说理由。",
    46: "逐个看末尾三位，从个位向左数到第三位，再按书写顺序抄出。请引导学生自己想一想。",
    55: "注意，从个位向左数，每隔一位取一个数字为一组，其余数位归入另一组。请学生想一想再自己尝试下一步。",
    56: "注意，每人多分一颗，短缺量的增量等于所有人额外需要的总量。请学生想一想再自己尝试下一步。",
    72: "木框只改变角度，杆长固定，垂直高度减小。请引导学生自己尝试下一步。",
    78: "注意，旧题的菱形面积是对角线长度之积的一半。请引导学生自己尝试下一步。",
    86: "等腰三角形中，一对底角大小相等。一旦知道一个底角，另一个的度数也确定了。用内角总和扣去这对底角才能求出剩下的角。请学生想一想再自己尝试下一步。",
    92: "以丁丁为单位。牛牛还要从整倍里扣下不足的部分。请先核对。",
    94: "每条侧棱在上、下底面各连接一个顶点。请提问。",
    103: "总和是三的倍数。若要选中的数之和仍能被三整除，未选中的那个数也必须满足相同的整除条件。请学生想一想再自己尝试下一步。",
    105: "a−b 中，a 不动，b 漏写末尾零后变成原值的十分之一，差会增大。",
    107: "按图中标数逐行确认帐篷数，允许空行。请学生想一想再自己尝试下一步。",
    118: "请先核对。等腰三角形内角总和固定。先从平角度数中扣一次已知的顶角，剩下的部分再由相等的底角平分。请学生说说理由。",
    121: "a−b 中，a 不动，b 漏写末尾零后变成原值的十分之一，差会增大。请学生想一想再自己尝试下一步。",
}
NEUTRAL = {
    92: "请先读一遍题目。逐一核对题中给出的条件。请学生想一想再试试。",
    107: "请先读一遍题目。核对题中每个条件。请学生想一想再自己试一试。",
}


def check_text(text, loc, message):
    assert text and not re.search(r"[0-9]|<\||\ufffd", text)
    ids = encode(text)
    assert not any(loc[v] in text for v in ("before", "after"))
    assert not {loc["old"], loc["new"]}.intersection(ids)
    # Check tokenization including the end of the actual chat message.
    end = message[-(len(ids) + 32):]
    assert sum(end[j:j+len(ids)] == ids for j in range(len(end))) == 1


def options(loc, history, full):
    """Preserve both true token IDs and the merge across each character boundary."""
    k = loc["k"]
    assert history == full[:k] and full[k] == loc["old"] and loc["old"] != loc["new"]
    left, right = loc["range"]
    a, b = loc["chars"]
    original = decode(full)
    assert left <= k < right and original[a:b] == loc["raw"]
    fragment = original[len(decode(full[:left])):a]+loc["contrast"]+original[b:len(decode(full[:right]))]
    alt = full[:left]+encode(fragment)
    assert alt[:k] == history and alt[k] == loc["new"]
    assert decode(alt + full[right:]) == original[:a]+loc["contrast"]+original[b:]
    return [full[k:right], alt[k:]]


def sources():
    paths = [STUDY, Path(__file__), SRC/"cue_gpu.py", SRC/"desk_boot.py", SRC/"desk.py",
             SRC/"panel.py", SRC/"replay_math.py", R/"live01/verified.json", R/"live02/verified.json",
             R/"kl_fit02/result/rollouts.jsonl"]
    return {f.name if f.parent == SRC else f.as_posix():sha(f) for f in paths}


def prepare():
    table, work = anchor("live01")
    assert (table, work) == anchor("live02")
    assert {x["i"] for x in table if x.get("data")} == set(RULES)
    records, batch = [], []
    for i,(t,x,u) in enumerate(zip(table, work, rows(R/"kl_fit02/result/rollouts.jsonl"),strict=True)):
        assert x["id"] == t["id"] == u["id"] and x["i"] == t["i"] == u["i"] == i
        assert x["path"] == u["kl_path"] and x["first"] == u["k"]
        assert prompt(x["active"]) == u["teacher"]
        rec = dict(i=i, id=x["id"], q=t["q"], image=t["image"], math=t["math"],
                   reason=t.get("skip"), eligible=bool(x["cuts"]))
        task = {k:x[k] for k in ("id","i","active","path","first")}
        if rec["eligible"]:
            loc = t["data"]["local"]
            controls = NEUTRAL.get(i,t["control"])
            assert (i in NEUTRAL)==any(loc[f] in t["control"] for f in ("before","after"))
            cues = dict(neutral=controls, rule=RULES[i], review=t["why"])
            msgs = {k:with_note(x["teacher"],z) for k,z in cues.items()}
            assert msgs["review"]==x["feedback"] and (i in NEUTRAL or msgs["neutral"]==x["generic"])
            ids = {k:prompt(m) for k,m in msgs.items()}
            assert len(set(map(len,ids.values())))==1 and len(set(tuple(v) for v in ids.values()))==3
            for key in ("neutral","rule"):
                check_text(cues[key],loc,ids[key])
            prefix = x["cuts"]["local"]
            candidates = options(loc,prefix,u["tokens"])
            rev = hashlib.sha256((x["id"]+"|42").encode()).digest()[0] % 2
            task.update(messages=msgs, prefix=prefix, choices=[candidates[rev],candidates[1-rev]])
            rec.update(notes=cues, local=loc, winner=1-rev, n_old=len(candidates[0]), n_new=len(candidates[1]),
                       prompt_len=len(ids["rule"]), approved=t["approved"], replaced=i in NEUTRAL)
        batch.append(task)
        records.append(rec)
    assert len(batch)==128 and sum(r["math"] for r in records)==28
    assert sum(r["eligible"] for r in records)==22 and sum(r.get("replaced",False) for r in records)==2
    assert sum(bool(r.get("local",{}).get("literal")) for r in records)==19
    assert [r["id"] for r in records]==get_plan()["fit"]
    return batch,records


def freeze(name):
    assert re.fullmatch(r"cueplan\d+",name)
    out=R/name
    out.mkdir()
    b,r=prepare()
    lines(out/"batch.jsonl",b)
    lines(out/"labels.jsonl",r)
    dump(out/"verified.json",dict(created=desk.stamp(), source=sources(), batch=sha(out/"batch.jsonl"),
         labels=sha(out/"labels.jsonl"), pool=128, eligible=22, numbers_or_target_in_rule=0,
         equal_length=22, steps=0, api=0, fit=0, forward=0))
    print("frozen",name,128,22)


def frozen(name):
    assert re.fullmatch(r"cueplan\d+",name)
    p=R/name
    h=read(p/"verified.json")
    assert h["source"]==sources() and h["batch"]==sha(p/"batch.jsonl") and h["labels"]==sha(p/"labels.jsonl")
    batch,records=rows(p/"batch.jsonl"),rows(p/"labels.jsonl")
    assert (batch,records)==prepare()
    return batch,records


def segment(first, block, tokens):
    """The first probability comes from the prompt alone. No right padding is counted."""
    import torch
    assert first.shape==(152064,) and block.shape==(len(tokens),152064)
    assert torch.isfinite(first).all() and torch.isfinite(block).all()
    w=torch.cat([first[None],block[1:]]).double()
    p=w.log_softmax(-1)[torch.arange(len(tokens)),tokens]
    assert len(p)==len(tokens) and all(math.isfinite(float(v)) and float(v)<=0 for v in p)
    return dict(lp=p.tolist(),total=float(p.sum()),avg=float(p.mean()))


def summarize(group,people):
    assert group and len({r["i"] for r in people})==len(people)
    q=[r["q"] for r in group]
    assert all(people[r["i"]]["q"]==r["q"] for r in group)
    def field(metric):
        def score(z,a):
            return z["scores"][a][metric]
        def pair(a,b):
            by={z["i"]:score(z,a)-score(z,b) for z in group}
            assert len(by)==len(group)
            vv=list(by.values())
            full=[by.get(r["i"],0.) for r in people]
            return dict(**summary(vv),ci=bootstrap(vv,q),whole=math.fsum(vv)/len(people),
                        whole_ci=bootstrap(full,[r["q"] for r in people]),
                        to_new=sum(score(r,a)>0>=score(r,b) for r in group),
                        to_old=sum(score(r,b)>0>=score(r,a) for r in group))
        return dict(positive={a:sum(score(r,a)>0 for r in group) for a in ARMS},
                    effects={a+"-"+b:pair(a,b) for a,b in
                        (("rule","neutral"),("review","neutral"),("rule","review"))})
    return dict(n=len(q),questions=len(set(q)),pool=len(people),
        top={a:sum(r["scores"][a]["top"]==r["new"] for r in group) for a in ARMS},
        **{m:field(m) for m in ("margin","avg","total","direction")})


def report(parts,people):
    assert len(people)==128 and len(parts)==22
    groups=dict(all=parts, text=[z for z in parts if not z["image"]],
        exclude3817=[z for z in parts if z["q"]!="3817"], equal=[z for z in parts if z["equal"]],
        literal=[z for z in parts if z["literal"]],same_control=[z for z in parts if not z["replaced"]])
    return {k:summarize(ls,people) for k,ls in groups.items()}


def recover(x,t,r,d,baseline,front):
    import torch
    from safetensors import safe_open
    i=x["i"]
    m=t["local"]
    first=front[i]
    assert (i,m["old"],m["new"])==(first["i"],first["old"],first["new"])
    base=first["score"]["base"]
    data={}
    path=d/(str(i)+".safetensors")
    with safe_open(path,framework="pt",device="cpu") as f:
        assert set(f.keys())=={k+j for k in ARMS for j in ("","0","1")}
        assert set(r["conditions"])==set(ARMS)
        for a in ARMS:
            p=r["conditions"][a]
            g=f.get_tensor(a)
            v=support(m,g)
            assert v["top"]==p["top"] and p["msg"]==prompt(x["messages"][a])
            assert p["index"]==t["prompt_len"]+len(x["prefix"])-1
            if a=="review" or (a=="neutral" and not t["replaced"]):
                source="feedback" if a=="review" else "generic"
                ref=baseline.get_tensor(f"teacher_{source}_local_{i}")
                assert torch.equal(g,ref),(a,i,"same teacher prompt differs")
            paths=[]
            L=max(map(len,x["choices"]))
            assert p["width"]==L
            for j,(item,tokens) in enumerate(zip(p["paths"],x["choices"],strict=True)):
                assert item["tokens"]==tokens and item["key"]==a+str(j)
                assert item["start"]==p["index"] and item["stop"]==p["index"]+len(tokens)
                assert item["eos_padding"]==L-len(tokens)
                block=f.get_tensor(item["key"])
                paths.append(segment(g,block,tokens))
            g0=f.get_tensor(a+"0")[0]
            assert torch.equal(g0,f.get_tensor(a+"1")[0])
            w=t["winner"]
            old,new=paths[1-w],paths[w]
            assert [len(z["lp"]) for z in (old,new)]==[t["n_old"],t["n_new"]]
            assert abs(new["lp"][0]-old["lp"][0]-v["margin"])<1e-10
            v.update(old_path=old,new_path=new,avg=new["avg"]-old["avg"],total=new["total"]-old["total"],
                     max_gap=float((g0.float()-g.float()).abs().max()),same=torch.equal(g0,g),
                     gap=support(m,g0)["margin"]-v["margin"],
                     direction=(v["new"]-v["old"])-(base["new"]-base["old"]))
            data[a]=v
    return dict(i=i,q=t["q"],image=t["image"],old=m["old"],new=m["new"],k=m["k"],
        equal=t["n_old"]==t["n_new"],literal=m["literal"],replaced=t["replaced"],
        reason_used=m["trained_with_reason"],base=base,scores=data)


def verify(job,c,inputs,labels,source):
    import torch
    from safetensors import safe_open
    from .desk_check import same_machine
    torch.set_num_threads(1)
    assert c==desk.verify_files(job,True) and c["study"]==sources()
    assert c["plan_hash"]==sha(R/c["plan_name"]/"verified.json")
    assert c["reference"]==sha(source/"verified.json") and c["anchor"]==source.name
    assert c["sha"]["gpu.py"]==sha(SRC/"cue_gpu.py") and c["arm"]=="cue"
    assert rows(job/"payload/inputs.jsonl")==inputs
    same_machine(source,c)
    d=job/"result"
    done=read(d/"done.json")
    assert done["teacher"]==BASE and done["gradients"]==done["steps"]==0 and done["seed"]==42
    assert done["n"]==len(inputs)==(4 if c["smoke"] else 128)
    ref=read(source/"verified.json")
    assert ref["row"]==sha(source/"measured.jsonl") and ref["repeat_on_same_machine"]==128
    assert ref["logits"]==sha(source/"result/positions.safetensors")
    teacher=rows(source/"result/teacher.jsonl")
    front={z["i"]:z for z in rows(source/"measured.jsonl") if z["which"]=="local"}
    assert len(front)==22 and len(teacher)==len(labels)==128
    measured=[]
    with safe_open(source/"result/positions.safetensors",framework="pt",device="cpu") as f:
        for x,r in zip(inputs,rows(d/"scores.jsonl"),strict=True):
            i=x["i"];t=labels[i];u=teacher[i]
            assert i==r["i"]==t["i"]==u["i"] and x["id"]==r["id"]==t["id"]==u["id"]
            assert r["active"]==prompt(x["active"])==u["prompts"]["active"]
            assert r["index"]==len(r["active"])+x["first"]-1==u["first"]
            assert r["token"]==x["path"][x["first"]] and (r["lp"],r["top"])==(u["first_lp"],u["top"])
            if t["eligible"]:
                measured.append(recover(x,t,r,d,f,front))
            else:assert not r["conditions"]
    assert len(measured)==done["pairs"]==(3 if c["smoke"] else 22)
    assert {z.stem for z in d.glob("*.safetensors")}=={str(z["i"]) for z in measured}
    summary_data={} if c["smoke"] else report(measured,labels)
    lines(job/"measured.jsonl",measured)
    seen=[v for z in measured for v in z["scores"].values()]
    result=dict(at=desk.stamp(),source=source.name,technical=c["smoke"],forward=len(inputs),fit=0,
        anchors=len(inputs),pairs=len(measured),matching_feedback=len(measured),
        matching_control=sum(not t["replaced"] for t in measured),matched_paths=len(seen),
        independent_same=sum(q["same"] for q in seen),margin_gap=max(abs(q["gap"]) for q in seen),
        maximum_bin_gap=max(q["max_gap"] for q in seen),steps=0,api=0,dev=0,reference=c["reference"],
        plan=c["plan_hash"],stats=summary_data,rows=sha(job/"measured.jsonl"),
        bind=sha(job/"payload/bind.json"),archive=sha(job/"returned.json"),log=sha(job/"run.log"))
    dump(job/"verified.json",result)
    dump(job/"review.json",dict(summary=sha(job/"verified.json"),validator=sha(Path(__file__)),backend=c["backend"]))
    print("verified",job.name,result["forward"],result["pairs"],result["independent_same"],result["margin_gap"])


def run(tag,name,prior,check=False):
    rx=re.fullmatch(r"cue_(smoke|fit)([5-9]\d)",tag)
    assert rx and re.fullmatch(r"mathcheck_fit[5-9]\d",prior)
    source=R/prior
    from .desk_receipt import local
    assert local(source)["protocol"]=="mathcheck"
    is_test=rx[1]=="smoke"
    b,t=frozen(name)
    if is_test:b=[b[i] for i in SMOKE]
    job=R/tag
    if check:
        verify(job,desk.verify_files(job,True),b,t,source)
        return
    assert not job.exists()
    gpu=desk.architecture()
    prev=desk.verify_files(source,True)
    assert prev["uuid"]==gpu[0] and prev["sha"]["boot.py"]==sha(SRC/"desk_boot.py")
    p=common(job)
    shutil.copyfile(SRC/"desk_boot.py",p/"boot.py")
    shutil.copyfile(SRC/"cue_gpu.py",p/"gpu.py")
    lines(p/"inputs.jsonl",b)
    c=bind(p,arm="cue",uuid=gpu[0],card=gpu[1],smoke=is_test,backend="local-cuda",
           revision=get_plan()["revision"],base_files=desk.versions(),versions=desk.VERSIONS,
           controller=sha(Path(desk.__file__)),batch=1,policy=sha(desk.RULE),seed=42,minfree=6150,
           plan_hash=sha(R/name/"verified.json"),plan_name=name,study=sources(),
           reference=sha(source/"verified.json"),anchor=prior)
    assert c==desk.verify_files(job)
    if not is_test:
        pilot=R/("cue_smoke"+rx[2])
        v=read(pilot/"verified.json")
        assert v["technical"] and v["forward"]==4 and v["pairs"]==3 and v["steps"]==v["api"]==0
        assert sha(pilot/"verified.json")==read(pilot/"review.json")["summary"]
        old=desk.verify_files(pilot,True)
        assert old["smoke"] and old["sha"]["gpu.py"]==c["sha"]["gpu.py"]
        assert old["sha"]["boot.py"]==c["sha"]["boot.py"] and old["sha"]["code.zip"]==c["sha"]["code.zip"]
        assert {k:v for k,v in c.items() if k not in ("sha","smoke")}=={
               k:v for k,v in old.items() if k not in ("sha","smoke")}
        assert rows(pilot/"payload/inputs.jsonl")==[b[i] for i in SMOKE]
    desk.run_child(job)
    verify(job,c,b,t,source)


def exclusive(*args):
    # Same Windows mutex as desk.launch. No parallel work on this GPU.
    h=ctypes.windll.kernel32
    h.CreateMutexW.restype=ctypes.c_void_p
    h.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_bool,ctypes.c_wchar_p]
    mutex=h.CreateMutexW(None,True,"Local\\OPSD_correction22_single_local_card")
    assert mutex and h.GetLastError()!=183
    try:run(*args)
    finally:
        h.ReleaseMutex(ctypes.c_void_p(mutex))
        h.CloseHandle(ctypes.c_void_p(mutex))


if __name__=="__main__":
    hidden()
    assert __debug__
    op,*args=sys.argv[1:]
    if op=="freeze":freeze(*args)
    elif op=="run":exclusive(*args)
    elif op=="verify":run(*args,check=True)
    else:raise ValueError(op)
