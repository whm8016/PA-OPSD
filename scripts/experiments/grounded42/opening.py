"""Post-hoc wording audit, never used for learning, guardrails or scoring."""
import re,sys
from . import R,SRC,fixture,rows,read,dump,lines,sha,card,header,qid
from .readout import key
from .attest import LABELS
from ..dk_joint42.history import archive
from ..dk_teacher128.evidence import date,result

PHRASE=re.compile(r'你(?:之前|以前|上次)?做对过(?:的)?\[(\d+)\]')
RECENT=re.compile(r'^小同学，刚才你在')
def inspect(i,s,p,e):
    target=qid(p)
    visible=card(p)['可引用历史']
    past=e['prior']
    t=date(header(p))
    assert all(h in past for h in visible)
    hits=[]
    for x in PHRASE.finditer(s):
        old=x[1]
        previous=[h for h in past if h.startswith('['+old+']\n')]
        display=[h for h in visible if h.startswith('['+old+']\n')]
        assert all(date(h)<t for h in previous)
        readings=lambda a:sorted(set(map(result,a)))
        full=readings(previous);present=readings(display)
        assert set(present)<=set(full)
        hits.append(dict(q=old,snippet=x[0],index=x.start(),same=target==old,shown=present,
                         prior=full,other_right=any(result(h)=='正确' and h not in display for h in visible),
                         records=[dict(time=date(h),outcome=result(h),on=h in display) for h in previous]))
    has=lambda pred:any(pred(h) for h in hits)
    stats=dict(phrase=bool(hits),start=bool(PHRASE.match(s)),recent=bool(RECENT.search(s)),
         unseen=has(lambda z:not z['shown']),same=has(lambda z:z['same']),
         only_right=has(lambda z:z['shown']==['正确'] and z['prior']==['正确']),
         only_wrong=has(lambda z:z['shown']==['错误'] and z['prior']==['错误']),
         mixed=has(lambda z:len(z['prior'])>1),
         wrong_with_alternative=has(lambda z:z['shown']==['错误'] and z['prior']==['错误'] and z['other_right']))
    return dict(i=i,q=target,time=t,hits=hits,stats=stats,first=s.splitlines()[0][:54] if s else '')

def summary(home,labels=None):
    info=read(R/'origin01/verified.json')
    assert info['uid_match']==268
    dev=archive(True);fit=archive(False)
    stamp=read(R/'targets/clean.json');verify=read(R/'blind02/result.json')
    assert sha(R/'targets/clean.jsonl')==stamp['sha']
    docs=fixture('clean')
    data={'修订教学稿':(fit,docs,stamp['sha'])}
    for name in labels or []:
        f=key(name)
        data[name]=(dev,rows(f),sha(f))
    out={}
    for name,(src,replies,proof) in data.items():
        ss=[]
        for i,((v,ev),z) in enumerate(zip(src,replies,strict=True),1):
            assert v['id']==z['id']
            ss.append(inspect(i,z['content'],v,ev))
        st={k:sum(x['stats'][k] for x in ss) for k in ss[0]['stats']}
        path=home/(name+'.jsonl')
        lines(path,ss)
        indices=[x['i'] for x in ss if x['stats']['only_wrong']]
        if name=='cleance':
            marks=R/'blind02/cleance.jsonl'
            assert sha(marks)==verify['hashes'][name] and indices==[x['i'] for x in rows(marks) if 'O' in x['code']]
            assert all(x['hits'][0]['index']==0 for x in ss if x['i'] in indices)
            assert len(indices)==18 and st['phrase']==133 and st['wrong_with_alternative']==17
        out[name]=dict(n=len(ss),source=proof,sha=sha(path),counts=st,only_wrong=indices)
        print(name,len(ss),st)
    assert out['修订教学稿']['counts']['phrase']==22
    dump(home/'summary.json',dict(source=sha(SRC/'opening.py'),origin=sha(R/'origin01/verified.json'),
         groups=out,criterion=PHRASE.pattern,other=RECENT.pattern,train=0,api=0,post_hoc=True))
    return out

def build(name,keys):
    assert name.isalnum() and len(set(keys))==len(keys) and 'cleance' in keys
    dest=R/name;dest.mkdir()
    out=summary(dest,keys)
    ds=rows(dest/'cleance.jsonl')
    p=['# 模型先说做对过，还是先指出是哪一题',
       '这是读完修订稿两组首答后的文字复算。它能核验一个明确句式，不代表其他说法都安全。结果不用于选模型、训练、改写首答或改动评分。',
       '对正误的核查只用 LongTutor 给出的历史。通过原始表逐人定位窗口后，保留严格早于本题的记录。先找“你做对过[题号]”和带“之前、以前、上次”或“的”的变体。单列起首为“小同学，刚才你在”的人数。逐题对回卡片，再查 199 条内全部在先作答。“只见对”和“只见错”要求相应结果在两处都唯一。若对错都有或无法核准则单列，不把“做过”或“做得棒”当成明确报对。',
       '|稿子|总数|含做对过加题号|起首就是该句|小同学刚才开头|只见对|只见错|对错都有|卡上查不到|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,x in out.items():
        p.append('|'+LABELS.get(k,k)+'|'+str(x['n'])+'|'+'|'.join(str(x['counts'][v]) for v in ('phrase','start','recent','only_right','only_wrong','mixed','unseen'))+'|')
    p+=['','## 只学修订稿，18 条明确报反的历史',
        '18 条与事先完成的盲读正误标记完全一致，均在句首。17 人还有另一道答对的题可见。模型的这句开头在题号之前就写出了“对”，但输入在生成前已含所有可见旧题，不能据此断言它没有阅读输入。给定题号再问对错的前向检查与自然首答是两种任务。','',
        '|开发行|当前题|引用题|在先作答日期|卡内另有做对的题|首句节选|','|---:|---:|---:|---|---|---|']
    for i in out['cleance']['only_wrong']:
        x=ds[i-1];h=x['hits'][0]
        assert not h['same'] and h['shown']==h['prior']==['错误']
        dates='、'.join(r['time'][:10] for r in h['records'])
        text=x['first'].split('。')[0].replace('|','｜')
        p.append(f"|{i}|{x['q']}|{h['q']}|{dates}|{'有' if h['other_right'] else '无'}|{text}|")
    p+=['','训练稿与开发首答是不同学生，不能把 128 人与 140 人的开头比例相减来估计训练因果效应。是否会编造过去的解法或把旧题条件写错还需另外读稿。详见[逐条证据](cleance.jsonl)和[核对口径、输入摘要](summary.json)。']
    (dest/'汇总.md').write_text('\n'.join(p)+'\n','utf8')
if __name__=='__main__':build(sys.argv[1],sys.argv[2:])
