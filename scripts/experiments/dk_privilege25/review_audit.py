"""Audit the distinction between a grounded quote and a correct, complete correction."""
import re
from collections import Counter
from . import R,read,rows,dump,lines,sha,FIT

def audit(job,dest):
    by_sample=[]
    fit=rows(FIT)
    roll=rows(job/"result/rollouts.jsonl")
    assert len(roll)==128
    for i,x in enumerate(roll):
        n=i//4+1
        prompt=read(job/"result"/f"request_{n:02}.json")[i%4]
        decision=read(job/"result"/f"review_{n:02}.json")["entries"][i%4]
        assert x["id"]==fit[i]["id"]==prompt["id"]==decision["id"]
        assert prompt["tokens"]==x["tokens"]
        path=R/"reviews"/(decision["key"]+".json")
        assert sha(path)==decision["response"]
        review=read(path)["choices"][0]
        text=(review["message"]["content"] or "").strip()
        reason=review["finish_reason"]
        answer=prompt["reply"]
        tail=len(prompt["tokens"])==192 and prompt["tokens"][-1] not in (151645,151643)
        quote=""
        if decision["used"]:
            assert reason=="stop" and text in decision["note"]
            quote=re.split("[｜|]",text,maxsplit=2)[1].strip().strip('“”「」"‘’')
            assert quote and quote in answer
            category="included"
        elif reason!="stop":
            category="review_truncated"
        elif text.startswith("修改"):
            category="rejected_edit"
        elif text.startswith("保留"):
            category="keep"
        else:
            category="uncertain_or_other"
        by_sample.append(dict(i=i+1,id=x["id"],category=category,hit_limit=tail,
            quote_at_limit=bool(quote and tail and answer.rstrip().endswith(quote)),
            used=decision["used"],quote=quote,draft=answer,review=text))
    lines(dest/"audit.jsonl",by_sample)
    result=dict(categories=dict(Counter(x["category"] for x in by_sample)),n=len(by_sample),
        drafts_at_limit=sum(x["hit_limit"] for x in by_sample),
        used_at_limit=sum(x["hit_limit"] and x["used"] for x in by_sample),
        quotes_at_limit=[x["i"] for x in by_sample if x["quote_at_limit"]],
        sha=sha(dest/"audit.jsonl"))
    assert result["categories"]["included"]==read(job/"verified.json")["notes"]
    dump(dest/"audit.json",result)
    print(result)

if __name__=="__main__":
    audit(R/"live_fit01",R/"paired01")
