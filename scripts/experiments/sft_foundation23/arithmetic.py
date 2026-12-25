"""Local exact arithmetic triage of literal numeric equalities only. Never train on these labels."""
import re,sys
from fractions import Fraction
from .review import get
from .common import *

NUM=r"(?:\d{1,8}(?:\.\d{1,5})?)"
EXPR=rf"{NUM}(?:[+\-*/]{NUM}){{1,10}}"
LITERAL=re.compile(rf"(?<![0-9a-zA-Z_.+\-*/^=)])({EXPR})=({NUM})(?![.0-9A-Za-z_+\-*/^=（(])")

def compute(text):
    """Parse only unsigned decimal operands and four operators. No source execution."""
    if not re.fullmatch(EXPR,text):
        raise ValueError("Not a literal expression")
    v,*tail=re.split(r"([+\-*/])",text)
    total=Fraction()
    term=Fraction(v)
    for i in range(0,len(tail),2):
        op=tail[i]
        num=Fraction(tail[i+1])
        if op=="*":term*=num
        elif op=="/":term/=num
        else:
            total+=term
            term=num if op=="+" else -num
    return total+term

def screen(text):
    t=text.translate(str.maketrans("＋−－×÷＝","+--*/="))
    t=t.replace(r"\times","*").replace(r"\div","/").replace(r"\cdot","*").replace("$","")
    # Detach an ordered-list prefix before collapsing spaces. "1. 1 + 5"
    # starts at 1, while "1.1 + 5" starts at the decimal 1.1.
    t=re.sub(r"(?m)^[ \t　]*[0-9]{1,3}[.．][ \t　]+(?=\d)","",t)
    t=re.sub(r"[ \t　]+","",t)
    results=[]
    for m in LITERAL.finditer(t):
        lhs,rhs=m.groups()
        try:
            ans=compute(lhs)
        except ZeroDivisionError:
            ans=None
        end = re.match(r"(?:…+|余)(\d{1,8})(?!\d)",t[m.end():])
        expr=m.group()
        match=ans==Fraction(rhs)
        if end and ans is not None and re.fullmatch(r"\d+/\d+",lhs):
            n,d=map(int,lhs.split("/"))
            a,b=divmod(n,d)
            match=Fraction(rhs)==a and int(end.group(1))==b
            ans=f"{a} 余 {b}"
            expr+=end.group()
        results.append(dict(expr=expr,expected=str(ans),match=match,
                     context=t[max(0,m.start()-20):m.end()+20]))
    return results

def main(out,tags):
    summary={}
    for name in ["trainV4","trainA","official"]+tags:
        if name.startswith("train"):
            rec=rows(dataset(name[5:])/"train.jsonl")
        elif name=="official":rec=rows(dataset("V4")/"check.jsonl")[-140:]
        else:rec=get(name)
        facts=[]
        for i,x in enumerate(rec,1):
            text=x.get("content",x.get("answer"))
            signals=screen(text)
            facts.append(dict(i=i,id=x["id"],equalities=signals,flag=any(not u["match"] for u in signals),text=text))
        save(out/(name+".jsonl"),facts)
        summary[name]=dict(n=len(facts),flag=sum(y["flag"] for y in facts),
                    any=sum(bool(y["equalities"]) for y in facts),count=sum(len(y["equalities"]) for y in facts),
                    flagged=[[y["i"],z["expr"],z["expected"]] for y in facts for z in y["equalities"] if not z["match"]])
        print(name,summary[name])
    dump(out/"verified.json",dict(source=sha(Path(__file__)),result=summary,api=0))
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2:])
