"""Local review cue for an explicit reference to the side of a stated equality.
A separate post-hoc check. It cannot alter either judge or an archived label."""
from collections import Counter
import re,unicodedata
from .v3_input import Path,sys,sha,get,many,write,save,pack
from .v3_metrics import tab

# Intentionally narrow. Chinese variable names and natural-language algebra are out of scope.
TOK=r'[a-zA-Z0-9.()+*/×÷\- \t$]+'
EQ=re.compile(r'(?<![a-zA-Z0-9_=<>!])(?P<left>'+TOK+r')=(?P<right>'+TOK+r')(?![a-zA-Z0-9_=])')
REF=re.compile(r'(?P<side>[左右])(?:边|侧)(?:的|有|存在|含有|含|上有|是)?(?:所有|几个)?[「“‘（(]?(?:\d+(?:\.\d+)?)?(?P<var>[A-Za-z]|未知数)(?![A-Za-z])')
MOVE=re.compile(r'同时|移项|移到|交换|换边|对调|挪到|两边都|左右互换|改写|整理成|化成|化简后|(?<!是)不是|没有|不含|假如|如果')
def sides(text):
    s=unicodedata.normalize('NFKC',text).replace('−','-')
    signals=[]
    for m in EQ.finditer(s):
        def normalize(x):return re.sub('[$ \t]','',x)
        a,b=normalize(m['left']),normalize(m['right'])
        if not a or not b or a.count('(')!=a.count(')') or b.count('(')!=b.count(')'):continue
        if not re.match(r'^[\da-zA-Z(+-]',a)or not re.match(r'^[\da-zA-Z(+-]',b):continue
        if not re.search('[a-zA-Z]',a+b)or len(set(re.findall('[a-zA-Z]',a+b)))!=1:continue
        if re.search('[a-zA-Z]{2,}',a+b):continue
        suffix=normalize(s[m.end():m.end()+95]).split('=')[0]
        for ref in REF.finditer(suffix):
            if MOVE.search(suffix[:ref.start()]):continue
            if re.match('吗|[?？]|不存在|没有|不在',suffix[ref.end():]):continue
            v=ref['var']
            if v=='未知数':v=re.search('[a-zA-Z]',a+b).group()
            here,other=(a,b) if ref['side']=='左' else (b,a)
            if v not in here and v in other:
                signals.append(dict(equation=a+'='+b,phrase=ref.group(),variable=v,claimed=ref['side'],
                    context=s[max(0,m.start()-7):m.end()+95]))
    return signals

def run(out,source,candidate):
    f=source/'rows.jsonl';g=candidate/'designed.jsonl'
    assert sha(f)==get(source/'status.json')['files'][f.name]
    assert sha(g)==get(candidate/'status.json')['files'][g.name]
    data=many(f);assert len(data)==1960
    flagged=[]
    for t in data:
        warnings=sides(t['reply'])
        if warnings:flagged.append(dict(key=t['key'],ic=t['ic'],reply=t['reply'],warnings=warnings))
    test=[(r['side'],sides(r['data']['MODEL'])) for r in many(g)if r['pair']=='等号两边']
    assert len(test)==2 and [bool(p) for name,p in test]==[False,True]
    assert any(x['key']=='c4-140'for x in flagged)
    tab(out/'check.csv',[dict(键=r['key'],数学IC=r['ic'],检查=r['warnings'],原文=r['reply'])for r in flagged])
    save(out/'status.json',dict(n=len(data),flagged=[t['key']for t in flagged],test=test,paid=0,
      inputs={str(p):sha(p)for p in (f,g)},code=sha(Path(__file__)),result=sha(out/'check.csv')))
    print(len(data),[v['key']for v in flagged])
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/n for n in sys.argv[2:]))
