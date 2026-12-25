"""Track known unsupported clauses, not just token counts, after sentence truncation."""
import math
import re
import sys
from pathlib import Path
from . import J,R,SRC,EOS,START,TEACHER,fixture,read,rows,lines,dump,sha,inputs
from .demo_trace import build as old_audit, load_job, span
from ..tutor_harness20.design import encode, ids, tokenizer

PAST=R/'trace01'
PREP=R/'cutcheck01'
ORDER=('b','trim','clean')
JOBS={'b':J/'b02','trim':R/'trim_fit03','clean':R/'clean_fit01'}
LEARN=read(R/'plan.json')['components']['learn.py']


def fractions(n,marked):
    assert type(n) is int and type(marked) is int and 0<=marked<n
    return dict(tokens=n,marked=marked,ce_part=marked/n,per_position=.5/(4*n),batch_part=.5*marked/(4*n))


def original_positions(text,quote):
    if quote is None or quote not in text:return None
    assert text.count(quote)==1
    start=text.index(quote)
    end=start+len(quote)
    t=ids(text)
    a=span(t,text,start,end)
    # Compare the result to a second alignment using character offsets.
    encoded=tokenizer().encode(text,add_special_tokens=False)
    assert encoded.ids==t
    hits=[i for i,(l,r) in enumerate(encoded.offsets) if r>start and l<end]
    assert hits==list(range(a['start'],a['end']))
    return dict(start=hits[0]+1,end=hits[-1]+1,coverage=a['coverage'],n=len(hits),raw=a['token_ids'])


def prepare(write):
    orig,stats=old_audit()
    assert read(PAST/'verified.json').items()>=stats.items()
    assert sha(PAST/'positions.jsonl')==read(PAST/'verified.json')['records'] and orig==rows(PAST/'positions.jsonl')
    by={u['i']:u for u in orig}
    expert,b,_=inputs()
    trim=fixture('trim')
    new=fixture('clean')
    a=read(R/'targets/trim.json')
    assert a['details']==sha(R/'targets/lengths.jsonl')
    info=[]
    for i,(e,x,y,z,l) in enumerate(zip(expert,b,trim,new,rows(R/'targets/lengths.jsonl'),strict=True),1):
        assert l['i']==i and l['id']==x['id']==y['id']==z['id']==e['id']
        assert all(x[k]==y[k]==z[k] for k in ('teacher','public','prediction'))
        assert x['content'].startswith(y['content'])
        rec=dict(i=i,replaced=x['content']!=e['content'],batch=(i-1)//4+1,known=i in by)
        quote=by[i]['original']['text'] if i in by else None
        if quote:
            assert rec['replaced'] and by[i]['old_target']==x['content'] and by[i]['target']==z['content']
            assert by[i]['in_short']==(quote in y['content']) and quote not in z['content']
            p=x['content'].index(quote)
            assert p+len(quote)<=len(y['content']) or p>=len(y['content'])
            rec['quote']=quote
        for k,v,lk in zip(ORDER,(x,y,z),('old','actual','target'),strict=True):
            s=v['content']
            loc=original_positions(s,quote)
            n=len(ids(s))+1
            assert n==l[lk]
            if loc and k=='b':
                assert all(loc[q]==by[i]['original'][q] for q in ['start','end','n','coverage'])
            rec[k]=dict(asked=bool(re.search('[?？]',s)),where=loc,**fractions(n,0 if loc is None else loc['n']))
        assert l['asked']==rec['trim']['asked']
        if rec['trim']['where']:
            assert rec['b']['where']==rec['trim']['where']
        info.append(rec)
    assert len(info)==128 and len(by)==17 and sum(v['replaced'] for v in info)==115
    out={}
    for k in ORDER:
        marked=[u[k] for u in info if u[k]['marked']]
        out[k]=dict(n=128,people=len(marked),asked=sum(t[k]['asked'] for t in info),
            tokens=sum(t[k]['tokens'] for t in info),marked=sum(t['marked'] for t in marked),
            ce_fraction=math.fsum(t['ce_part'] for t in marked)/len(info),
            branch_share=math.fsum(t['batch_part'] for t in marked)/32)
        assert math.isclose(out[k]['ce_fraction'],2*out[k]['branch_share'])
    assert [out[k]['tokens'] for k in ORDER]==[22570,9191,9191]
    assert [out[k]['people'] for k in ORDER]==[17,14,0]
    assert out['b']['marked']==202
    if write:PREP.mkdir()
    f=PREP/'positions.jsonl'
    if write:lines(f,info)
    assert rows(f)==info
    report=dict(rows=sha(f),version=sha(Path(__file__)),old=sha(PAST/'verified.json'),groups=out,
        learn=LEARN,commands=sha(R/'targets/lengths.jsonl'),dev=0,api=0,training=0)
    if write:dump(PREP/'verified.json',report)
    assert read(PREP/'verified.json')==report
    return info,out


def verify(tag):
    assert re.fullmatch('cuttrace[0-9]{2}',tag)
    data,summary=prepare(False)
    confirmed={}
    src={'b':inputs()[1],'trim':fixture('trim'),'clean':fixture('clean')}
    proofs={}
    for k,j in JOBS.items():
        logs=load_job(j)
        assert read(j/'verified.json')['start']==START and read(j/'verified.json')['teacher']==TEACHER
        assert sha(j/'payload/learn.py')==LEARN
        body=(j/'payload/learn.py').read_text('utf8')
        assert all(v in body for v in ('0.5 * (ce * mask).mean()', '(ce / len(rows)).backward()', 'keep = [1] * len(gold)'))
        assert len(logs)==128 and len(rows(j/'result/steps.jsonl'))==32
        observed=[]
        for u,t,x in zip(data,logs,src[k],strict=True):
            r=u[k]
            assert x['id']==t['id'] and t['prompt']==encode(x['public'])
            assert t['gold']==ids(x['content'])+[EOS] and r['tokens']==len(t['gold'])
            assert t['keep']==[1]*r['tokens'] and math.isclose(t['weight'],.5,abs_tol=3e-8)
            assert len(t['ce_gradient'])==len(t['gold'])
            assert all(0<=v<math.inf for v in t['ce_gradient'])
            part=r['where']
            if not part:continue
            s,e=part['start']-1,part['end']
            assert t['gold'][s:e]==part['raw']
            direct=t['ce_gradient'][s:e]
            assert len(direct)==part['n'] and all(0<v<math.inf for v in direct)
            observed.append(dict(i=u['i'],batch=u['batch'],positions=len(direct),positive=sum(v>0 for v in direct),
                start=s+1,end=e,first_logit=len(t['prompt'])-1+s,min_gradient=min(direct),
                max_gradient=max(direct),scalar_per_token=r['per_position']))
        assert len(observed)==summary[k]['people'] and sum(x['positive'] for x in observed)==summary[k]['marked']
        confirmed[k]=observed
        proofs[k]=dict(verified=sha(j/'verified.json'),returned=sha(j/'returned.json'),
                       rollouts=sha(j/'result/rollouts.jsonl'),learner=sha(j/'payload/learn.py'))
    d=R/tag
    d.mkdir()
    dump(d/'gradients.json',confirmed)
    content=['# 旧稿缩短后，编造的那几句还在学吗','',
        '固定 128 人里，115 份目标换成了 DeepSeek 的原稿，其余 13 份沿用专家稿。两次 AI 阅读都指出其中 17 份有未经证实的具体动作或错因。沿用当时登记的 17 段原话，每人一处。这次只查同一人的那段原文有没有直接参与示范学习，不作近义判读。','',
        '|组别|含问号的稿数|全部正文及结束符|仍有原话的人数|覆盖词元中有 CE 直接梯度|占整批示范分支权重|',
        '|---|---:|---:|---:|---:|---:|']
    for k,label in zip(ORDER,['旧稿','截短旧稿','修订稿']):
        a=summary[k]
        content+=['|%s|%d|%d|%d|%d|%.3f%%|'%(label,a['asked'],a['tokens'],a['people'],a['marked'],a['ce_fraction']*100)]
    content+=['','每个人的示范先按自己的正文词元数加一个结束符取平均，再把每批四人的损失平均。表里对 128 人等权，先逐人算原话所占比例，再求平均。表中比例是示范分支内部的，示范和在线两部分合计时还要乘 0.5。它只说明目标里的系数，不代表真实损失数值或更新幅度。','',
        '同样一段话，示范越短，每个位置在示范里分到的权重越大。只留开头可能同时保住不该学的话，又丢掉真正让孩子动笔的问题。问号包括填空占位等用法，不能当作有效提问。','',
        '## 第 109 人','']
    for k,label in zip(ORDER,['旧稿','截短旧稿','修订稿']):
        v=data[108][k]
        content+=[f"**{label}**　{v['tokens']} 个词元，其中 {v['marked']} 个覆盖原标记。",'',
                  '> '+src[k][108]['content'].replace('\n','\n> '),'']
    content+=['## 逐人核查','',
        '|训练行|登记原话|原稿覆盖位置|截短后覆盖位置|原稿内占比|截短稿内占比|','|---:|---|---|---|---:|---:|']
    for u in data:
        if not u['known']:continue
        a,b=[u[k] for k in ('b','trim')]
        def show(x):
            w=x['where']
            return str(w['start'])+'–'+str(w['end']) if w else '无'
        content+=['|%d|%s|%s|%s|%.2f%%|%.2f%%|'%(u['i'],u['quote'],show(a),show(b),100*a['ce_part'],100*b['ce_part'])]
    content+=['','位置从 1 开始，边界词元可能覆盖相邻符号。只核对示范正文的直接交叉熵。自写稿及冻结教师的备课另行计算。相同的旧话未出现，不排除模型仍会换个方式讲错。','',
              '[原始标记](../trace01/17句的监督位置.md) · [全部 128 人的位置](../cutcheck01/positions.jsonl) · [实测直接梯度](gradients.json) · [核对记录](verified.json)']
    p=d/'截短后还学什么.md'
    p.write_text('\n'.join(content)+'\n','utf8')
    dump(d/'verified.json',dict(program=sha(Path(__file__)),prepared=sha(PREP/'verified.json'),artifacts=proofs,
        gradients=sha(d/'gradients.json'),summary=summary,report=sha(p),dev=0,api=0,training=0))
    print(summary)


if __name__=='__main__':
    if sys.argv[1:]==['stage']:print(prepare(True)[1])
    else:verify(sys.argv[1])
