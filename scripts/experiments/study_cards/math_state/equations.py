"""Small independent checks on explicit relations. Never pass solved values to the tutor."""
from fractions import Fraction as Q
import re
from .structure import extract

def certify(s):
    """Return a checkable certificate on narrow literal patterns, or abstain."""
    a=extract(s)
    digit=re.search(r"差为(\d+),[^,.]*?(被减数末尾多写了一个0|减数个位的0漏掉了),结果算出的差是(\d+)",s)
    if digit:
        correct,wrong=Q(digit[1]),Q(digit[3])
        if a.digit=="minuend" and a.zero=="append":
            x=(wrong-correct)/9
            y=x-correct
            check=10*x-y
            change="10X-Y"
        elif a.digit=="subtrahend" and a.zero=="drop":
            y=(wrong-correct)*10/9
            x=y+correct
            if y%10:return
            check=x-y/10
            change="X-Y/10"
        else:return
        if min(x,y)<0 or any(n.denominator!=1 for n in (x,y)) or x-y!=correct or check!=wrong:return
        return dict(type="digit",roles=["被减数","减数"],equations=[f"X-Y={correct}",f"{change}={wrong}"],
                    audit_only=[int(x),int(y)],source=digit[0])
    # Bind two names twice. A single quantity is known, or their *difference* is given.
    known=re.search(r"有(?P<l>男生|女生)(?P<val>\d+)人,(?P=l)人数比(?P<r>女生|男生)人数的",s)
    diff=re.search(r"(?P<l>[\u4e00-\u9fa5]{2})比(?P<r>[\u4e00-\u9fa5]{2})多(?P<val>\d+)[^,.]*,已知(?P=l)[^,.]*比(?P=r)的",s)
    buy=re.search(r"(?P<l>[\u4e00-\u9fa5]{2})买了(?P<val>\d+)个(?P<unit>[\u4e00-\u9fa5]{2}),它买的(?P=unit)的数量是(?P<r>[\u4e00-\u9fa5]{2})的",s)
    add=re.search(r"(?P<r>[\u4e00-\u9fa5]{3})吃了一些[^,.]*,(?P<l>[\u4e00-\u9fa5]{3})比它多吃(?P<d>\d+)个,(?P=l)吃了(?P<val>\d+)个,(?P=r)吃了个",s)
    m=known or diff or buy or add
    if m and m["l"]!=m["r"]:
        if add:
            k,d=Q(1),Q(m["d"])
        else:
            rel=re.match(r"(\d+)倍(多|少)(\d+)",s[m.end():])
            if not rel or a.ratio not in ("plus","minus"):return
            k,d=Q(rel[1]),Q(rel[3])*(1 if rel[2]=="多" else -1)
        denom=k-int(bool(diff))
        if not denom:return
        val=Q(m["val"])
        r=(val-d)/denom
        l=k*r+d
        if l-r*int(bool(diff))!=val or min(l,r)<0 or any(n.denominator!=1 for n in (l,r)):return
        total=bool(known and re.search(r"共有人[.]?$",s))
        if not total and not re.search(re.escape(m["r"])+r"(?:有|买了|吃了)[人张个]",s[m.start():]):return
        sign="+" if d>=0 else "-"
        return dict(type="comparison",roles=[m["l"],m["r"]],source=m[0],
                    equations=[f"{'L-R' if diff else 'L'}={val}",f"L={k}R{sign}{abs(d)}"],
                    goal="L+R" if total else "R",audit_only=[int(l),int(r),int(l+r if total else r)])
    transfer=re.search(r"(?P<l>[\u4e00-\u9fa5]{2})和(?P<r>[\u4e00-\u9fa5]{2})原来一?共有(?P<n>\d+)块巧克力,(?P=l)给了?(?:(?P<d>\d+)块给(?P=r)|(?P=r)(?P<b>\d+)块)后,这时(?P=r)的巧克力(?:数量)?是(?P=l)的(?P<k>\d+)倍",s)
    twins=re.search(r"(?P<l>甲)、(?P<r>乙)两个小朋友有相同数量的巧克力,如果甲给乙(?P<d>\d+)块,那么乙的巧克力数量就是甲的(?P<k>\d+)倍",s)
    removal=re.search(r"(?P<l>乒乓球)和(?P<r>羽毛球)共(?P<n>\d+)个,拿走(?P<d>\d+)个(?P=l)后,(?P=l)的个数是(?P=r)的(?P<k>\d+)倍",s)
    mixed=re.search(r"(?P<l>[\u4e00-\u9fa5]{2})和(?P<r>[\u4e00-\u9fa5]{2})共有邮票(?P<n>\d+)张.如果(?P=l)再增加(?P<add>\d+)张,(?P=r)拿出(?P<d>\d+)张,(?P=l)的张数就是(?P=r)的(?P<k>\d+)倍",s)
    m=transfer or twins or removal or mixed
    if not m or m["l"]==m["r"]:return
    d,k=Q(m["d"] or m["b"]),Q(m["k"])
    if twins:
        if k<=1:return
        n=2*d*(k+1)/(k-1)
        initial="L=R"
    else:
        n=Q(m["n"])
        initial=f"L+R={n}"
    if transfer or twins:
        dl,dr=-d,d
        x=n/(k+1)
        y=x*k
        relation=f"R'={k}L'"
    else:
        dl,dr=(-d,Q(0)) if removal else (Q(m["add"]),-d)
        y=(n+dl+dr)/(k+1)
        x=y*k
        relation=f"L'={k}R'"
    l,r=x-dl,y-dr
    if l+r!=n or (twins and l!=r) or min(x,y,l,r)<0 or any(t.denominator!=1 for t in (x,y,l,r)):return
    return dict(type="balance",roles=[m["l"],m["r"]],source=m[0],
                equations=[initial,f"L'=L{int(dl):+d}",f"R'=R{int(dr):+d}",relation],
                total_change=int(dl+dr),audit_only=dict(before=[int(l),int(r)],after=[int(x),int(y)]))

def anchor_check(items):
    want={"768":("none","none","one","single"),"2189":("plus","none","one","single"),
          "770":("minus","none","one","single"),"771":("minus","none","difference","single"),
          "3261":("minus","none","one","total"),"1101":("plain","transfer","sum","after"),
          "1104":("plain","out","sum","pair"),"2276":("plain","mixed","sum","after"),
          "2277":("plain","transfer","equal","before")}
    audited={}
    for q,expected in want.items():
        a=extract(items[q]["body"])
        assert (a.ratio,a.flow,a.given,a.target)==expected,(q,a)
        audited[q]=certify(items[q]["body"])
    for q in ("3816","3817"):audited[q]=certify(items[q]["body"])
    expected={"768":[88,78,78],"2189":[24,9,9],"770":[31,18,18],"771":[154,54,54],"3261":[27,15,42],
              "3816":[350,260],"3817":[134,120]}
    for q,v in expected.items():assert audited[q]["audit_only"]==v,(q,audited[q])
    for q,prev,nxt in (("1101",[12,20],[8,24]),("1104",[420,100],[400,100]),
                       ("2276",[53,27],[63,21]),("2277",[12,12],[6,18])):
        assert audited[q]["audit_only"]==dict(before=prev,after=nxt),(q,audited[q])
    return audited
