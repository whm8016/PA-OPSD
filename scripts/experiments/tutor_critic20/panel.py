"""Bind past draft IDs and both unmodified open reviews to the locked math positions."""
from . import ARMS, ARCHIVE, BASES, C, D0, DK, DRAFT, FIT, NOTES, PINS, PRE, read, rows, sha
from ..tutor_harness20.design import ids, encode, tokenizer
from ..tutor_feedback20.qualify import review_prompt, additional_views, qualify
from ..tutor_loss20.signals import get_positions

PLAIN={
    6:'核对题意是否清楚',
    7:'核对题意，再继续',
    8:'核对题意，再决定下一步',
    9:'核对已知条件，再决定下一步',
    10:'核对题意，确认无误后再继续',
    11:'核对题意，再想想这些条件能得到什么',
    12:'核对已知条件，再想想这些条件能得到什么',
    13:'核对题目中的各个条件，再想想这些条件能得到什么',
    14:'核对题干中的已知量和问题，再决定下一步',
    15:'核对已知量和要求的量，确认无误后再继续',
    16:'核对已知量和要求的量，再想想这些条件能得到什么',
    17:'核对题干中的已知量和问题，再想想这些条件能得到什么',
    18:'核对已知条件和解题过程中的每一步，确认无误后再继续',
    19:'核对已知条件和解题过程中的每一步，再想想这些条件能得到什么',
    20:'仔细核对已知条件和解题过程中的每一步，再想想这些条件能得到什么',
}


def inputs():
    assert all(sha(p)==h for p,h in PINS.items())
    cfg=read(PRE/"frozen.json")
    assert sha(NOTES)==cfg["labels"] and sha(DRAFT)==cfg["drafts"]
    assert sha(D0/"panel.jsonl")==cfg["panel"]
    assert all(len(ids(s))==n for n,s in PLAIN.items())
    fit, panel, draft, dk, lab=map(rows,[FIT,D0/"panel.jsonl",DRAFT,DK/"feedback_source.jsonl",NOTES])
    out=[]
    tok=tokenizer()
    for i,(x,m,b,d,y) in enumerate(zip(fit,panel,draft,dk,lab,strict=True)):
        assert x["id"]==m["id"]==b["id"]==d["id"]==y["id"]
        assert b["tokens"]==m["trajectory"] and x["public"]==m["messages"]["public"]
        assert x["teacher"]==m["messages"]["joint"] and m["current"]==y["q"]
        assert d["used"]==(qualify(d["text"],b["content"],d["reason"])=="used")
        assert y["index"]==d["i"]==i
        a=y["anchor"]
        loc=list(range(a["begin"],a["end"])) if a else []
        assert a.get("ids",[])==[b["tokens"][j] for j in loc]
        assert bool(loc)==(y["label"]!="none")
        marks=get_positions(lambda z:tok.decode(z,skip_special_tokens=False),b["tokens"],y["q"])
        prompts={k:encode(m["messages"][k]) for k in BASES}
        assert prompts["public"]==b["prompt"]
        prompts["dk"]=encode(review_prompt(x["teacher"],d["text"])) if d["used"] else prompts["joint"]
        prompts["own"]=prompts["joint"]
        prompts["dk_hide"]=encode(additional_views(x,d["text"],"")["dk_redacted"]) if d["used"] else prompts["joint"]
        prompts["own_hide"]=prompts["joint"]
        comment={}
        if y["label"]=="wrong":
            reason=y["evidence"]
            for k,advice in [("clue",reason),("generic",PLAIN[len(ids(reason))])]:
                comment[k]="原稿中的数学步骤需要检查。\n"+advice
                prompts[k]=encode(review_prompt(x["teacher"],comment[k]))
            assert len(prompts["clue"])==len(prompts["generic"])
        else:
            prompts["clue"]=prompts["generic"]=prompts["joint"]
        assert tuple(prompts)==ARMS
        out.append(dict(id=x["id"],index=i,seq=b["tokens"],locations=loc,prompts=prompts,
                        q=y["q"],cluster=y["cluster"],label=y["label"],strict=y["strict"],kind=y["kind"],
                        in_first=any(j<8 for j in loc),in_op=bool(set(marks["operator"])&set(loc)),
                        op_positions=marks["operator"],comment=comment,dk=d["used"]))
    assert len(out)==128 and sum(bool(x["comment"]) for x in out)==37
    return out


def bind():
    data=inputs()
    ck=read(C/"verified.json")
    assert ck["stage"]=="matched"
    ret=read(C/"returned.json")
    assert ret["exit"]==0 and sha(C/"return.tar")==ret["archive"]
    assert all(sha(C/f)==h for f,h in ret["files"].items())
    probes=rows(C/"result/probes.jsonl")
    comments=rows(C/"result/reviews.jsonl")
    draft=rows(DRAFT)
    fit=rows(FIT)
    for x,b,c,y,f in zip(data,probes,comments,draft,fit,strict=True):
        assert x["id"]==b["id"]==c["id"]==y["id"]==f["id"] and x["seq"]==b["tokens"]
        assert x["index"]==b["i"]==c["i"]
        ps=x["prompts"]
        assert ps["public"]==b["prompt"] and ps["joint"]==b["variants"]["baseline"]["prompt"]
        assert x["dk"]==("dk_old" in b["variants"])==("dk_redacted" in c["values"])
        if x["dk"]:
            assert ps["dk"]==b["variants"]["dk_old"]["prompt"] and ps["dk_hide"]==c["values"]["dk_redacted"]["prompt"]
        assert qualify(c["text"],y["content"],c["finish"])==c["kind"]
        own=c["kind"]=="used"
        x["own"]=own
        assert own==("self_open" in c["values"])==("self_redacted" in c["values"])
        if own:
            for k,m in additional_views(f,"",c["text"]).items():
                key={"self_redacted":"own_hide","self_open":"own"}[k]
                ps[key]=encode(m)
                assert ps[key]==c["values"][k]["prompt"]
        assert max(map(len,ps.values()))+len(x["seq"])<=32768
    return data


def checks():
    # Every teacher used here has already produced row-aligned probabilities in C or D,
    # except for the two new, equal-cost teacher notes. Verify all matches locally.
    by={}
    for x in rows(ARCHIVE):
        if x["arm"] in BASES:
            by[(x["id"],x["arm"])]=x
    assert len(by)==128*len(BASES)
    c0={x["id"]:x for x in rows(C/"result/probes.jsonl")}
    c1={x["id"]:x for x in rows(C/"result/reviews.jsonl")}
    return by,c0,c1
