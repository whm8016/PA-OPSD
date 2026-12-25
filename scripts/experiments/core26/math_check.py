"""Judge-only reference sheet. None of these files are in any model payload."""
from . import *
from .plan import verify,DATA
from collections import Counter
from itertools import combinations,combinations_with_replacement
from math import factorial,comb,isqrt
from decimal import Decimal
from datetime import date,timedelta
from ..grounded42.readout import normalize
import sys,re

def arith():
    """Recompute numerical targets without using model text or hidden student solutions."""
    def only(fn):
        values=[k for k in range(501) if fn(k)]
        assert len(values)==1,values
        return values[0]
    d=only(lambda n:7*n+12==68 and n>3)
    n=only(lambda n:2*n-10==n-2)
    v=only(lambda v:6*(v+3)==8*(v-3))
    t=only(lambda n:4*n+2*(45-n)==136)
    youngest=only(lambda y: y+2*(y-4)==61)
    m=[(g*500+(10-g)*800+(4-g)*1000+(2+g)*700,g) for g in range(5)]
    assert min(m)==(11000,4)
    assert {sum(t)%2 for t in combinations([7]*5+[5]*4+[3]*3,5)}=={1}
    assert Decimal('0.90')==Decimal('0.900') and Decimal('0.90').as_tuple().exponent!=Decimal('0.900').as_tuple().exponent
    assert (date(2018,10,1)+timedelta(days=27)).isoweekday()==7
    assert (3/3+3/3)==2 and (1+2-3)==0 and 5+5*5==30 and 1+3-4-5+6==1
    assert 9>2**3 and 1999%2==1 and (7+7)%2==0 and 43+6==7*7
    check={255:only(lambda x:4*(x-2)==22+3*x),3816:(3240-90)//9,6602:90-50+3,
      1105:only(lambda x:x+10==3*(80-x-6)),3669:(48+8)//2,2287:only(lambda d:d>5 and 137==d*22+5),
      2669:factorial(3),1267:4*16-4,1106:[3*25,only(lambda x:3*x-20==x+20+10)],
      2999:youngest,2277:only(lambda x:x+6==3*(x-6)),2190:7*4//(18-4),
      4328:only(lambda x:2*x+3*x+2==30+6*x-8*x),2431:6*d+3,374:only(lambda x:(x/2+20)/2==20),
      1337:(561-40+10)*2//3,1982:only(lambda x:x+20==2*(100-x)),3015:sum(range(1,38,4))+sum(range(4,41,4)),
      2278:30-(30-5-5),4144:180-30*2,2715:[t,45-t],1263:[4+9*3,(49-4)//3+1],
      1035:only(lambda s:s==3*(s-12)),1510:sum(10**p-1 for p in range(1,6)),
      5697:only(lambda x:x-24==x/7+24),441:only(lambda x:x-(50-x)==10),
      435:sum(sum(a)==9 for a in combinations_with_replacement(range(1,10),3)),
      1063:[n,n-2],5928:only(lambda x:2*(x-2)+2==x+1),6826:6+30//10,
      5562:64*20+75*25,2119:6*(v+3),443:factorial(4),6937:[isqrt(121),isqrt(121),12*12-121],
      3500:list(range(1,4)),1052:3+14*10,3650:[4*15-4,15**2],
      1296:6*only(lambda x:6*x-10==8*x-24)-10,4209:10+(350-2*40)//(40+50),
      439:[57*99+57,67*47+52*67+67],405:62-(46-6),366:only(lambda x:4*x+2*(25-x)==80),
      232:min(m)[0],2850:sum(a+b==6 for a,b in combinations_with_replacement(range(7),2)),
      4086:only(lambda x:2*(x-(96-x))==48),2432:list(divmod(7985,135)),4346:only(lambda x:7*x-17==39),
      2396:comb(9,2),1217:only(lambda x:x/2+150-50==300),3641:only(lambda x:x+2*x+2==320)}
    return {str(k):v if isinstance(v,list) else [v] for k,v in check.items()}

def rubric():
    data={}
    for s in (S/'dev_math.tsv').read_text('utf8').splitlines():
        q,a,r,t=s.split('\t');assert q not in data and min(map(len,[a,r,t]))>0
        data[q]=dict(answer=a,relation=r,trap=t)
    return data

def build(tag):
    verify()
    target=R/tag;target.mkdir()
    d=rows(DATA/'dev.jsonl')
    ids=[qid(x) for x in d if 'image_' not in header(x)]
    by={qid(x):normalize(header(x).split('知识点:')[0].split(']\n',1)[1]) for x in d}
    db=rubric();calc=arith()
    assert len(ids)==86 and set(db)==set(ids) and len(db)==63
    for q,nums in calc.items():
        actual=list(map(int,re.findall('[0-9]+',db[q]['answer'].split('（')[0])))
        assert actual==nums,(q,nums,actual)
    items=[dict(q=q,n=ids.count(q),question=by[q],**m,checked=q in calc) for q,m in db.items()]
    lines(target/'questions.jsonl',items)
    md=['# 63 道文字题的核对依据','',
       '仅供评测。只核验回复中涉及的关系和当次引导，不要求导师讲出完整答案。全 140 人中，86 人可仅凭文字核对，另 54 人需要图片。下表保留了题号，供研究者查原文，未给学生模型或自教师。答案与关系由 Codex 整理，不是 LongTutor 官方的评分标签。数值检查只校验列式后的计算，不能代替对题意的独立复核。','',
       '|编号|人数|题面|参考结果|关键关系|判读要点|','|---|---:|---|---|---|---|']
    for z in items:md.append('|'+ '|'.join(str(k).replace('|','/').replace('\n',' ') for k in list(z.values())[:6])+'|')
    (target/'文字题核对表.md').write_text('\n'.join(md)+'\n','utf8')
    out=dict(n=140,text=len(ids),images=140-len(ids),unique=len(db),numeric=len(calc),manual=sorted(set(db)-set(calc)),
             api=0,definitions=sha(S/'dev_math.tsv'),rule=sha(R/'判读约定.md'),dev=sha(DATA/'dev.jsonl'),
             files={x.name:sha(x) for x in target.iterdir()})
    dump(target/'verified.json',out);print(out)
if __name__=='__main__':build(sys.argv[1])
