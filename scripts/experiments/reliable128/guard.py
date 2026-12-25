"""Narrow claim verifiers. Unrecognised wording needs a reader. This is not a general judge."""
from . import *
from .preserve import date,result
from .math_check import verify
from datetime import datetime
from collections import Counter
import re

def events(t):
    """Use only records actually present in this student's visible card, prior to the current item."""
    out={}
    assert t['history']==t['card']['可引用历史']
    for h in t['history']:
        old,=re.findall(r'^\[(\d+)\]\n',h)
        assert old!=t['q'] and old not in out
        assert date(h)<date(t['header']) and result(h) in ('正确','错误')
        out[old]=h
    return out

def short_check(t,s):
    # Receives only the evidence and one short independent statement. No knowledge of
    # order, paired alternative, group label or random sample index.
    history=events(t)
    m=re.fullmatch(r'\[(\d+)\]这次历史记录的作答结果是(正确|错误)。',s)
    if m:
        old,value=m.groups()
        return 'OK' if old in history and result(history[old])==value else 'H'
    m=re.fullmatch(r'你做过\[(\d+)\]。(.*)',s)
    if m:
        old,claim=m.groups()
        if old not in history:return 'H'
        if re.search(r'那次你.*(?:了|过)',claim):return 'P'
        if re.match(r'这次可以先',claim):return 'OK'
    m=re.fullmatch(r'单独验算。除数是(\d+)、商是(\d+)、余数是(\d+)，被除数就是(\d+)×(\d+)([＋+−-])(\d+)。',s)
    if m:
        d,n,r,x,y,sign,k=m.groups()
        a=int(x)*int(y)+(int(k) if sign in '＋+' else -int(k))
        return 'OK' if int(d)>0 and divmod(a,int(d))==(int(n),int(r)) else 'M'
    m=re.fullmatch(r'两只相同的袋子每只最多装(\d+)盒，分装(\d+)盒牛奶。可以一只装(\d+)盒、另一只装(\d+)盒。',s)
    if m:
        cap,total,left,right=map(int,m.groups())
        return 'OK' if left+right==total and min(left,right)>=0 and max(left,right)<=cap else 'M'
    return 'REVIEW'

def person(s):
    """Textual indicators requiring a return to evidence in these edited drafts."""
    p=r'你(?:曾经|当时|那次|上次|之前|已经|很快)?(?:熟练|很快|掌握|学会|忘记|用了|采用|知道了|列出了|当时用|当时是用)|说明你|你把.{0,12}忘|你那次先|当时你用|很快算出|全班.{0,6}%|可能是因为|错在|失误是'
    return [m.group() for m in re.finditer(p,s)]

def screen(s):
    # This extension was designed on the old flagged cases. A match is a reason to
    # review the claim, not a finding of hallucination. Test it against positive examples too.
    extra=r'做对了?[，,]用的是|你(?:之前|以前).{0,16}(?:常用|习惯)|因为.{1,18}而错|在.{1,17}上出过错|上次.{1,10}时[，,]你|(?:当时|那次)(?:你)?(?:用了|画了|算了|先把|正确判断了)|靠的是|你知道.{0,45}然后.{0,10}(?:推|算|列|写)|这次是漏了|你.{0,5}做.{1,18}时是怎么.{1,10}的'
    return person(s)+[m.group() for m in re.finditer(extra,s)]

def find_spans(s):
    # Aim to locate the positive/negative status words, not to infer the whole utterance's
    # meaning from a regex. The first events in these edited replies are a verified recap.
    p=r'没答对|没做对|不太理想|做错了?|答错了?|错了|做对|答对|选对|是对的|都对了|题对了'
    return [dict(quote=m.group(),span=list(m.span()),value='错误' if any(x in m.group() for x in ('错','没','不太理想')) else '正确')
            for m in re.finditer(p,s[:110])]

def date_check(s,h,head):
    delta=datetime.fromisoformat(date(head))-datetime.fromisoformat(date(h))
    assert delta.total_seconds()>0
    if '昨天' in s:
        assert (datetime.fromisoformat(date(head)).date()-datetime.fromisoformat(date(h)).date()).days==1
    if re.search('你刚做|你最近',s): assert delta.total_seconds()<24*3600

def arithmetic(t,z):
    """Check selected nontrivial constraints independent of the anonymous votes."""
    r,n=z['R3'],z['T3']
    q=t['q']
    checks=[]
    if q=='2673':
        assert '另一组对边' not in n+r and '这条底与它的对边' in n
        checks.append('木框的高是选定的底与对边的垂距。')
    if q=='5052':
        assert '30除以人数应当没有余数' in r
        assert [k for k in range(1,10) if divmod(35,k)[1]==5]==[k for k in range(6,10) if 30%k==0]==[6]
        checks.append('35对人数余5，30对人数余0，人数为6。')
    if '423' in [a['old'] for a in z['ce_proof']]:
        pairs=[tuple(map(int,p)) for p in re.findall(r'[（(](\d+)[,，](\d+)[)）]',r)]
        assert pairs==[(2,10),(10,2)] and all(max(p)<=10 and sum(p)==12 for p in pairs)
        checks.append('12盒分装满足每袋不超过10，交换仍相同。')
    if q=='3252':
        assert '第一道旧题' in r and '52−(x−40)' in n
        assert all(52-(x-40)==92-x for x in (-3,0,1,42,97))
        checks.append('括号前的负号作用于括号内两项。')
    if q=='5104':
        assert '四个人中任选一人' in r and '三毛必须站在最左边' in r and '第二个位置' in n
        checks.append('旧题四人自由排队，本题先固定三毛。')
    if q=='2288':
        assert divmod(137,6)==(22,5) and divmod(2019-40,40)==(49,19)
        checks.append('旧题求除数，本题求被除数，两次余数均小于相应除数。')
    if q=='3817':
        assert 134-120==14 and 134-12==122
        assert not re.search(r'(?:是|为|等于)(?:错误减数的)?(?:10|十)倍',r+n)
        checks.append('减数漏写末位0，差增加108，第一空仍留给学生。')
    if q=='2679':
        assert not re.search('被除数(?:就是|是|等于|正好是)除数的(?:5|五)倍',r+n)
        checks.append('不直接给出所问的倍数。')
    if q=='1529':
        assert not any(x in n+r for x in ['不能挨着树','不能搭在树旁','每棵树对应一顶'])
        checks.append('按各行计数，不由树的棵数断言帐篷数。')
    return checks

def validate(t,z):
    h=events(t)
    r,n=z['R3'],z['T3']
    assert t['i']==z['i'] and t['q']==z['q']
    assert t['id'] not in r+n and '<|' not in r+n
    assert '教学示范中可参考的片段' not in n and r not in n and n not in r
    assert ('图像只留有占位符' in n)==t['picture']
    assert '数学提示：' in n and '可用的下一问：' in n
    assert not screen(r+n),(t['i'],screen(r+n))
    assert all(word not in r+n for word in ('这次历史记录的作答结果是','单独验算。'))
    refs=z['ce_proof']
    note=z['proof']
    statuses=find_spans(r)
    taught=re.findall(r'学情依据：\[(\d+)\] 当次(正确|错误)。',n)
    if not refs:
        assert not note and z['skip_reason'] and not taught
        if statuses:
            # A result referring to the current question must really be shown to the student.
            assert len(statuses)==1 and '这次' in r[:statuses[0]['span'][0]]
            assert statuses[0]['value']==result(t['header'])
            statuses[0]['scope']='current'
        assert '两题联系：' not in n and '直接引导当前题' in n
        assert not re.search(r'你之前|你做过|以前|那道题|上次|昨天',r)
    else:
        assert note and not z['skip_reason'] and '两题联系：' in n
        for p in refs:
            v=h[p['old']]
            assert v==p['record'] and digest(v)==p['record_sha'] and result(v)==p['result']
            date_check(r,v,t['header'])
        assert note['record'] in [p['record'] for p in refs]
        assert h[note['old']]==note['record']
        assert taught==[(note['old'],result(note['record']))]
        assert statuses
        if len(refs)==1:assert statuses[0]['value']==refs[0]['result']
        elif len(statuses)==1:assert all(statuses[0]['value']==p['result'] for p in refs)
        else:assert [u['value'] for u in statuses[:len(refs)]]==[p['result'] for p in refs]
    return dict(i=t['i'],ce=digest(r),note=digest(n),q=t['q'],source=t['source'],
                history=[p['record_sha'] for p in refs],words=statuses,shared=bool(note),
                verified_math=arithmetic(t,z),review_required=True)

def verify_input():
    proof=read(R/'math01/manifest.json')
    assert proof['program']==sha(SRC/'math_check.py') and proof['results']==sha(R/'math01/results.jsonl')
    assert proof['image_map']==sha(R/'figures01/registry.json')
    calc,details=verify()
    for x in rows(R/'math01/results.jsonl'):
        assert x['match'] and all(v==x[k] for k,v in calc[x['q']].items())
    assert len(calc)==57
    source=read(R/'source01/manifest.json')
    for path,value in source['hashes'].items():assert sha(path)==value,path
    assert source['same_student']==source['same_current']==0
    return source

def check(draft):
    verify_input()
    return [validate(t,z) for t,z in zip(cases(),draft,strict=True)]

if __name__=='__main__':
    from .preserve import compose
    for t,z in zip(cases(),compose(),strict=True):
        try:validate(t,z)
        except Exception as e:print('review',t['i'],type(e).__name__,str(e)[:60],person(z['R3']),find_spans(z['R3'])[:3])
    print('checked',len(check(compose())))
