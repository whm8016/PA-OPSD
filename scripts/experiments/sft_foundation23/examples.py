"""Track one repeated current problem and four contrasting single replies across the full 140-person runs."""
from .review import get
from .common import *
import sys

IDS=[4,10,23,33,52,72,73,106]
EXTRA=[20,76,92,113]
EXPECTED={3816:"原被减数设为 x、减数为 y，则 x−y=90，10x−y=3240，两式相减有 9x=3150。原被减数为 350。",
 20:"四个 3 可列成 3÷3+3÷3=2。左结合时 3÷3÷3=1/3。",
 76:"用 x 表示瓶数，应有 6(x+3)=8(x−3)，x=21，共 144 朵。",
 92:"第十五项是 3+14×10=143。",
 113:"上海到深圳与北京到广州的单位费用较低，可同时满足两条路线，上海向深圳运 6 台，北京向广州运 4 台、向深圳运 6 台。共 11000 元。"}

def main(out,tag,mark):
    yy=get(tag)
    assert len(yy)==140 and len(mark)==12 and set(mark)<={"E","U","P"}
    ids=[x["i"] for x in yy if "[3816]" in x["q"]]
    assert ids==IDS
    outrows=[]
    for j,k in enumerate(IDS+EXTRA):
        x=yy[k-1]
        outrows.append(dict(i=k,id=x["id"],tag=tag,q=x["q"],ended=x["ended"],answer=x["answer"],
                            mark=mark[j],check=EXPECTED[3816 if j<8 else k]))
    save(out/"cases.jsonl",outrows)
    dump(out/"verified.json",dict(n=140,tag=tag,q="3816",n_q=len(ids),error_ids=[j for i,j in enumerate(IDS) if mark[i]=="E"],
        n_error=mark[:8].count("E"),n_review=mark[:8].count("U"),all_12=mark,n_illustrations=4,
        status={"E":"有明确错误","U":"有疑点","P":"未发现明确错误，可能未讲完整"},
        scope="Post-hoc illustrations only. Not held-out performance.",api=0,code=sha(Path(__file__)),data=sha(out/"cases.jsonl")))
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
