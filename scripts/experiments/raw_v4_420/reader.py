"""Portable local reader. Renders verified comparisons only. No network requests."""
import ast,csv,sys
from ..sft_foundation23.common import *
def table(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def main(out,pair,links):
    root=out.parent
    matrix=root/pair/"paired.csv"
    evidence=root/links/"links.csv"
    a=table(matrix)
    b=table(evidence)
    public=rows(root/"pack02/V4/dev.jsonl")
    stats=read(root/pair/"verified.json")["results"]
    assert len(public)==140 and len(a)==len(b)==len(stats)*280
    pairs={}
    for x,h in zip(a,b,strict=True):
        epoch=x["轮次"]
        arm=x["示范"]
        n=int(x["开发行"])
        assert (epoch,arm,str(n),x["首答"])==(h["轮次"],h["组别"],h["行号"],h["首答"])
        assert public[n-1]["id"]==x["ID"] and public[n-1]["public"][1]["content"]==h["模型可见内容"]
        row=pairs.setdefault(epoch,{}).setdefault(n,dict(i=n,q=x["题号"]))
        assert arm not in row
        row[arm]=dict(text=x["首答"],size=int(x["词元数"]),eos=x["正常停止"]=="True",
            scores=[None if x[k]=="nan" else float(x[k]) for k in ("历史","策略","连贯","易懂","Content")],
            links=ast.literal_eval(h["旧题及间隔秒"]))
    for e,vals in pairs.items():
        for arm in ("raw","clean"):
            assert len(vals)==140
            scores=[r[arm]["scores"][-1] for r in vals.values()]
            measured=stats[e if e.startswith("e") else "e"+e][arm]
            assert sum(x is not None for x in scores)==measured["graded"]
            if all(x is not None for x in scores):assert abs(sum(scores)/140-measured["mean"][-1])<1e-8
    template=Path(__file__).with_name("reader.html")
    payload=dict(pairs=pairs,stats=stats,public=[x["public"][1]["content"] for x in public])
    source=template.read_text("utf8").replace("/*DATA*/",json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c"))
    dest=out/"逐人对照.html"
    dest.write_text(source,encoding="utf8")
    dump(out/"verified.json",dict(rows=len(a),pairs=len(a)//2,epochs=list(pairs),sha=sha(dest),template=sha(template),
        data=sha(matrix),links=sha(evidence),script=sha(Path(__file__)),calls=0))
if __name__=="__main__":main(Path(sys.argv[1]),*sys.argv[2:])
