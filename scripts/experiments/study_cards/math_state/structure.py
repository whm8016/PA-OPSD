"""Conservative shallow Chinese maths relations. Takes only the masked stem."""
from dataclasses import dataclass, asdict
import re
from functools import lru_cache

NUM = r"\d+(?:\.\d+)?"
UNITS = "人件块只本颗张个根支元枚吨页斤条位辆棵箱千克台米朵套把升名桶粒瓶"
RATIO = re.compile(rf"(?P<k>{NUM})倍(?!数)(?:(?:还|再|又)?(?P<sign>[多少])(?:了)?(?P<offset>{NUM}))?")
CLAUSES = re.compile(r"[,.:?!;。！？；]")
GIVE = re.compile(rf"(?:送|交|转|分)?给了?(?:\d+[{UNITS}]给|(?:[^,\d.]{{1,5}}))\d*[{UNITS}]?|(?:取出|拿出|倒出)[^,。.]{{1,14}}(?:给|放入|倒入)|流入")
LEAVE = re.compile(r"拿走|拿出|取出|卖掉|卖出|借走|借出|吃掉|用去|吃了|运走|运出|送出|分走|减少")
ARRIVE = re.compile(r"放进|放回|放入|倒入|运进|增加|添上|添加|再买|买回|又[^,.]{0,8}买了|调入|调进")
STOCK = re.compile(r"(?:\d|[几某]|一些|若干|同样多|一半)(?:多|余)?[人件块只本颗张个根支元枚吨页斤条辆棵箱千克台朵套把升名桶粒瓶笼]|书架|水池|人数|钱数|巧克力|卡片|苹果|库存|仓库|货场|[甲乙]班")
SKIP = re.compile(r"图形|几何|周长|边长|面积|位数|数位|火柴|给出|给定|方阵|行列|倍数|数字|正方|车速|每小时|每分钟|分配方案")
PAIR = re.compile(r"两[人个]|二人|甲[和、与]?乙|(?:和|与|、).{1,6}(?:共|都|各)|(?:给|送给).{1,9}(?:后|,).{0,22}(?:还比|反而比|[相一]同|一样多|同样多|倍|多少|少了)|从.{1,8}层.{0,25}层")
ZERO = re.compile(r"(被减数|(?<!被)减数|加数|因数)[^,.]{0,10}?(末尾|个位)[^,.]{0,10}?(漏|多写|少写|添|去掉|丢|抹)")
DIGIT = re.compile(r"(被减数|(?<!被)减数|加数|因数)[^,.]{0,15}(看成|写成|错看|看错|看漏|漏写|多写)")
TARGETS=("total","pair","before","after","single","other")
FLOWS=("transfer","in","out","mixed","unknown")
RATIOS=("plain","plus","minus","multiple","unknown")
GIVENS=("sum","difference","equal","one","other")
DIGITS=("addend","minuend","subtrahend","factor")
FAMILIES=("ratio","balance","digit","add")
@dataclass(frozen=True)
class Structure:
    ratio:str="none"
    flow:str="none"
    given:str="other"
    target:str="other"
    digit:str="none"
    zero:str="none"
    additive:bool=False
    image:bool=False
    k:str=""
    offset:str=""
    evidence:tuple=()
    def families(self):
        return tuple(key for key,test in zip(FAMILIES,(
             self.ratio in RATIOS[:-1], self.flow in FLOWS[:-1], self.digit!="none",self.additive)) if test)
    def signature(self,f):
        return {"ratio":self.ratio,"balance":self.flow,"digit":(self.digit,self.zero),"add":"add"}[f]
    def features(self):
        result=[float(x in self.families()) for x in FAMILIES]
        for val,keys in ((self.ratio,RATIOS),(self.flow,FLOWS),(self.given,GIVENS),
                         (self.target,TARGETS),(self.digit,DIGITS),(self.zero,("drop","append"))):
            result.extend(float(val==k) for k in keys)
        return result+[float(self.image),float(self.k=="2"),float(bool(self.offset))]
    def record(self):
        return dict(asdict(self),families=self.families())

def endpoint(s):
    parts=[v for v in CLAUSES.split(s.replace("[图]","")) if v]
    tail=parts[-1] if parts else ""
    prev=parts[-2] if len(parts)>1 else ""
    if re.search(r"分别|各有|各是|各为|两[个数].{0,4}是和|[和与]这两个",tail) or (
        re.search(r"(?:有|是|为|了|买来|\(\)).{0,6}[个只本元张人棵块米岁]$",prev)
        and not re.search(r"\d|[多少]|比|倍",prev)
        and re.search(r"[个只本元张人棵块米岁]$",tail)):
        return "pair",prev+","+tail
    if re.search(r"(?:总共|一共|共有|合计|总数|共需|一共有|共花|和是|和为|总价|加起来|共[多少人])",tail) and "比" not in tail:
        return "total",tail
    if re.search(r"原来|原有|最初|原先|起初|开始|原本|原[是为]",tail):
        return "before",tail
    if re.search(r"现在|这时|此时|后来|还[有剩]|最后|剩下",tail):
        return "after",tail
    if re.search(rf"(?:有|买了|吃了|是|为|共|得|数|花了?|要|重|长|今年|应付|存书|多少|几|[甲乙])(?:\(\))?(?:多少|几)?[{UNITS}岁块]|[^\d][人岁]|[^\d][个只本张元米]$",tail):
        return "single",tail
    return "other",tail

def stock(s):
    if SKIP.search(s) or not STOCK.search(s):return "none",()
    gift=GIVE.search(s)
    out=LEAVE.search(s)
    inc=ARRIVE.search(s)
    if gift and (re.search(r"分给|平均|每人|每个|各分|发给|恰好分",s) and not PAIR.search(s)):
        gift=None
    if gift and PAIR.search(s) and ("给" in gift[0] or "层" in s):
        return "transfer",(gift[0],)
    if gift and re.search(r"再给|另给|又给",s):
        inc=inc or gift
    if gift and re.search(r"送给|交给|转给",s):
        out=out or gift
    if out and inc:return "mixed",(out[0],inc[0])
    if out:
        if re.search(r"每[人天只]|天吃了|\d只.{1,4}\d天|共用去|一共用去|多吃|比.{1,5}少吃",s) or re.search(r"吃了一些",s):
            return "none",()
        return "out",(out[0],)
    if inc and not re.search(r"分给|每人|乘|平均分",s):
        return "in",(inc[0],)
    if gift and re.search(r"给.{1,10}(?:后|此时|这时)",s):
        return "unknown",(gift[0],)
    return "none",()

@lru_cache(maxsize=20000)
def extract(s):
    """Signs are relative to the stated RHS, e.g. L = kR - d is 'minus'."""
    matches=[]
    for m in RATIO.finditer(s):
        ctx=s[max(0,m.start()-20):m.start()]
        if re.search(r"扩大|缩小|增加到|变成|放大|增长到|减小到|乘以|增加了|翻了",ctx[-6:]):continue
        if not re.search(r"的$|比[^,.]{1,10}$|[是为占有][^,.]{1,15}$|相当于[^,.]{1,12}$",ctx):continue
        matches.append(m)
    evidence=[]
    ratio="none"
    k=offset=""
    if matches:
        evidence.extend(m[0] for m in matches)
        ratio="multiple" if len(matches)>1 else {"多":"plus","少":"minus",None:"plain"}[matches[0]["sign"]]
        if len(matches)==1:
            k=matches[0]["k"]
            offset=matches[0]["offset"] or ""
    elif "倍" in s and "倍数" not in s and ("[图]" in s or "如图" in s):
        ratio="unknown"
    flow,quotes=stock(s)
    evidence.extend(quotes)
    target,clause=endpoint(s)
    if clause:evidence.append(clause)
    equal=re.search(r"一样多|相同数量|同样多|数量相同|原来相等",s)
    total=re.search(r"(?:一共|共|总共|合计|总数|和是|和为|总和)[^,.]{0,7}?\d+",s)
    diff=re.search(r"比[^,.倍]{1,9}?(?:多|少|大|小)(?:了)?\d+(?![.\d]*倍)|差[为是]\d+",s)
    one=re.search(rf"(?:有|买了|吃了|是|为|存书|今年|重|长|价钱|原有)(?:男生|女生)?\d+[{UNITS}岁]",s)
    given="other"
    for label,m in (("sum",total),("equal",equal),("difference",diff),("one",one)):
        if m:
            given=label
            evidence.append(m[0])
            break
    add=re.search(r"比[^,.倍]{1,9}?(?:多|少)(?:吃|了|买)?\d+",s)
    if add and "倍" not in add[0]:evidence.append(add[0])
    z=ZERO.search(s)
    if z and "0" not in s[z.start():z.end()+6]:z=None
    d=z or DIGIT.search(s)
    digit=zero="none"
    if d:
        evidence.append(d[0])
        digit={"被减数":"minuend","减数":"subtrahend","加数":"addend","因数":"factor"}[d[1]]
        if z:zero="append" if z[3] in ("多写","添") else "drop"
    return Structure(ratio,flow,given,target,digit,zero,bool(add and "倍" not in add[0] and not d),
                     "[图]" in s or "如图" in s,k,offset,tuple(evidence))
