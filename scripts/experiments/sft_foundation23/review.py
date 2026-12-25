"""Local card-vs-response review utility. Rows are never fed to training."""
import re,sys,html
from collections import Counter
from .common import *

def get(tag):
    if tag in ("a","v4"):
        output=rows(R/(tag+"read01")/"public.jsonl")
    else:
        output=rows(R/(tag+"_formal/result/responses.jsonl"))
    dev=rows(dataset("A" if tag.startswith("a") else "V4")/"dev.jsonl")
    assert len(output)==len(dev)==140
    result=[]
    for i,(x,y) in enumerate(zip(dev,output,strict=True),1):
        assert x["id"]==y["id"] and x["prompt"]==y["prompt"]
        q,his=x["public"][1]["content"].split("学情记录\n",1)
        hs=json.loads(his.splitlines()[0])["可引用历史"]
        result.append(dict(i=i,q=q.split("知识点:")[0][4:],id=x["id"],prompt=x["public"],history=hs,
                      answer=y["content"],ended=y["tokens"][-1] in EOS))
    return result

def clean(s):
    return re.sub(r"\s+|\$|question_\d+-image_\d+|\*\*|\[\d+\]\s*(?:填空|单选|判断|选择|多选)[:：]","",s)

def lines(tag,begin,end,length):
    for x in get(tag)[begin-1:end]:
        print(x["i"],clean(x["answer"])[:length],"|"," ".join(("+" if i.endswith("正确") else "-")+clean(i.split("知识点:")[0])[:27] for i in x["history"]))

def build(out,tag):
    result=get(tag)
    code=(out/"marks.txt").read_text("utf8").splitlines()
    c=Counter()
    codes=[]
    for row,line in zip(result,code,strict=True):
        n,label,*note=line.split(" ",maxsplit=2)
        assert row["i"]==int(n)
        assert label in ["S","E","U","N"] and (label not in ["E","U"] or note)
        status={"S":"可支持","E":"无依据或矛盾","U":"待定","N":"无个体断言"}[label]
        c[status]+=1
        row.update(verdict=status,note="".join(note))
        codes.append(row)
    assert len(codes)==140
    save(out/"review.jsonl",codes)
    dump(out/"verified.json",dict(n=140,tag=tag,source=sha(Path(__file__)),marks=sha(out/"marks.txt"),counts=c,api=0))
    print(tag,c)

if __name__=="__main__":
    if sys.argv[1]=="show":
        lines(sys.argv[2],*map(int,sys.argv[3:]))
    else:
        build(Path(sys.argv[1]),sys.argv[2])
