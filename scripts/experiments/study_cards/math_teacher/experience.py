"""One human-reviewed rule from actual live rollouts, with an equal-length topic control."""
from tokenizers import Tokenizer
from . import ROOT
from .mechanism import TRAIN
from .ship import pin
from .support import validate
from ..math_state.panel import TOKENIZER,encode
from ...tutor_repair.task import digest,read,write,rows,add
NOTE={"updated":"复核转送题。先圈定合计的是谁。两人之间转送，一方少、另一方同量增加，合计不扣。若拿出统计范围，合计才减少。先问转送后合计变不变。",
      "sham":"复核转送题。先看一遍题目的叙述，再看一遍问题。两人之间转送，准备一段适合课堂使用的反馈。请留意措辞是否自然，语句是否通顺。成稿后再读一次。"}
PROOF=[("live_42",6,99,"(32 - 4) ÷ (3 + 1)"),("live_314",1,231,"原来的32块，减去小青给出去的4块")]

def run(out,proof):
    rec=read(pin(proof,"verified.json"))
    assert rec["stage"]=="g1" and rec["strict_determinism"]
    p,r,spec,cfg,done=validate(rec["name"])
    assert rec["archive"]==digest(ROOT/rec["name"]/"return.tar")
    data=rows(r/"rollouts.jsonl")
    active=[x for x in data if x["arm"]=="live"]
    assert len(active)==24 and set(x["i"] for x in active)==set(TRAIN)
    seq={}
    for tag,step,i,part in PROOF:
        x,=[x for x in active if (x["key"],x["step"],x["i"])==(tag,step,i)]
        assert part in x["content"]
        seq[str(i)]=dict(tag=tag,step=step,phrase=part,student=x["student"])
        add(out/"errors.jsonl",{k:x[k] for k in ("key","step","i","content","seed","student","ended")})
    tok=Tokenizer.from_file(str(TOKENIZER))
    texts={a:{} for a in NOTE}
    lengths={}
    for r0 in rows(p/"training.jsonl"):
        i,q=str(r0["i"]),r0["q"]
        assert (i in seq)==(q=="1101")
        activate=q=="1101"
        if activate:
            assert "小青给$$4$$块给大朋后" in r0["public"][-1]["content"]
            assert "拿走20个乒乓球" in r0["teacher"][-1]["content"]
        assert r0["prompt"]==encode(tok,r0["public"])
        n={}
        for name,content in NOTE.items():
            messages=[dict(t) for t in r0["teacher"]]
            texts[name][i]=content if activate else ""
            messages[-1]["content"]+="\n"+texts[name][i]
            n[name]=len(encode(tok,messages))-len(r0["teacher_ids"])
        assert n["sham"]==n["updated"]
        lengths[i]=n
        add(out/"samples.jsonl",dict(i=int(i),q=q,activate=activate,delta=n))
    assert len(lengths)==6
    assert 32-4+4==32 and 520-20==500
    memory=dict(source=proof,plan=rec["protocol"]["plan"],record=digest(pin(proof,"verified.json")),
      rollouts=digest(r/"rollouts.jsonl"),errors=seq,who="Codex",texts=texts,extra_tokens=lengths,
      condition="转出与接收者都在同一求和范围，且所问为两人的现总量或它的函数。",
      contrast="1104 从两类球的合计中拿走球，球已离开计数范围，应扣。求两人的差时也不能套总量不变。",
      scope="仅1101两人。2291两分支各追加相同换行。已有提示已区分拿走和转送，本次细化为要先问的检查。",
      api=0,auxiliary_demos=0,extra_answers=0)
    write(out/"memory.json",memory)
    print(lengths)
