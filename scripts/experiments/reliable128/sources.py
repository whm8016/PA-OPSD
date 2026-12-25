"""Follow each historical demonstration to the saved author request. No inference, no APIs.

Only the first frozen review is used for this descriptive analysis. It deliberately
does not consume outcomes of the primary blind comparison or any development answers.
"""
from . import *
from .appendix import render,tab
from .prepare import author
from ..dk_joint42 import OLD as HIST, PIN

from collections import defaultdict
import sys

D=R/'source_route01'
STRATEGY={'Analogical Transfer':'类比迁移','Stepwise Scaffolding':'分步引导','Retrieval Practice':'回忆练习','Conceptual Explanation':'概念解释'}
METRICS={'P':'无据的旧解法、速度或错因','S':'无据的掌握或个人状态','M':'明确数学错误','A':'直接给出至少一小问的答案','HPSMVAI':'任一核查风险（含待核、依图）'}

def trace():
    q=R/'repair01'
    assert sha(q/'round1.jsonl')==read(q/'manifest.json')['round1']
    assert sha(R/'blind1/authored.jsonl')==read(R/'blind1/manifest.json')['author']
    assert sha(R/'source01/author.jsonl')==read(R/'source01/manifest.json')['jobs']
    initial=rows(q/'round1.jsonl')
    old=[HIST/f for f in ('demo_source.jsonl','demo.jsonl','joint.jsonl')]
    for p in old:assert sha(p)==PIN[p],p
    requests=read(HIST/'demo/jobs.json')
    assert requests==read(HIST/'demo_retry/jobs.json')
    new=rows(R/'source01/author.jsonl')
    raw=rows(R/'blind1/authored.jsonl')
    expert=rows(old[2]);ce=rows(old[1]);source=rows(old[0])
    result=[]
    for n,(t,x,y,z,r,j,response,prior,fit) in enumerate(zip(cases(),expert,ce,source,requests,new,raw,initial,rows(FIT),strict=True)):
        assert n==z['i']==t['i']-1==prior['i']-1==j['i']-1==response['i']-1
        assert t['id']==x['id']==y['id']==z['id']==fit['id']
        assert r==x['public']==y['public']==fit['public']
        assert fit['prediction']==x['prediction']==y['prediction'] and '预测诊断：'+x['prediction'] in r[1]['content']
        assert '教学策略：'+t['strategy']in r[1]['content']
        assert len(r)==2 and '不猜测学生的具体解法'in r[0]['content'] and '不直接给最终答案'in r[0]['content']
        assert x['content']not in str(r) and t['T0']not in str(r) and '教师备课'in str(fit['teacher'])
        assert t['R0']==y['content']==fit['content']
        fp,=[p for p in (HIST/'demo'/f'{n:03d}.json',HIST/'demo_retry'/f'{n:03d}.json')if p.is_file()]
        obj=read(fp);assert obj['model']==MODEL
        v=obj['choices'][0];output=(v['message']['content']or'').strip()
        assert output==z['text'] and z['chars']==len(output) and v['finish_reason']==z['reason']
        passed=v['finish_reason']=='stop'and bool(output)and '<|im_'not in output and '<|endoftext|>'not in output
        assert passed==z['used']==(t['source']=='DK')
        assert y['content']==(output if passed else x['content'])
        if not passed:assert z['reason']=='length'
        assert j['messages']==author(t) and t['R0'] in j['messages'][1]['content']
        assert t['math'] in j['messages'][1]['content'] and t['ask'] in j['messages'][1]['content']
        assert t['T0']not in str(j['messages'])
        assert response['opening']==(t['link']['sentence'] if t['link']else '')
        assert response['opening']+response['body']==response['R2'] and sha(response['path'])==response['sha']
        assert prior['source']==t['source']and t['q']==prior['q']
        result.append(dict(i=t['i'],q=t['q'],source=t['source'],strategy=t['strategy'],prediction=x['prediction'],
             R0=prior['R0'],T0=prior['T0'],R2=prior['R2'],T2=prior['T2'],picture=t['picture'],
             historical_request=digest(r),historical_output=sha(fp),finish=z['reason'],old_demo=digest(t['R0']),
             second_request=digest(j),second_output=response['sha'],assembled=digest(response['R2']),
             expert=digest(x['content']),teacher=digest(t['T0'])))
    assert len(result)==128 and sum(r['source']=='DK'for r in result)==115
    return result

def pick(r,key):
    return r['strategy']=='Analogical Transfer'if key=='analog'else r['source']=='DK'

def analyze(data):
    dk=[r for r in data if pick(r,'DK')]
    ex=[r for r in data if not pick(r,'DK')]
    def group(group):
        return dict(n=len(group),q=len({r['q']for r in group}),picture=sum(r['picture']for r in group),
            **{tag:sum(tag in r['R0']for r in group)for tag in 'PSMAL'},T=sum('P'in r['T0'] for r in group))
    strategies={}
    for s in STRATEGY:
        g=[r for r in dk if r['strategy']==s]
        diag,={r['prediction']for r in g}
        strategies[s]=dict(**group(g),diagnosis=diag)
    def paired(g):
        table={}
        for tag in METRICS:
            col=defaultdict(list)
            for r in g:
                key=tuple(int(bool(set(r[k])&set(tag)))for k in ('R0','R2'))
                col[key].append(r['i'])
            table[tag]=dict(n=len(g),old=col[1,0],new=col[0,1],both=col[1,1],neither=col[0,0])
        return table
    match={}
    for q in sorted({x['q']for x in dk},key=int):
        g=[r for r in dk if r['q']==q]
        a=[r for r in g if pick(r,'analog')];b=[r for r in g if not pick(r,'analog')]
        if a and b:match[q]=dict(analog=group(a),rest=group(b))
    assert len(match)==5
    matched=[r for r in dk if r['q']in match]
    def by_analogy(g):return dict(analog=group([r for r in g if pick(r,'analog')]),rest=group([r for r in g if not pick(r,'analog')]))
    assert {v['i']for v in data if 'M'in v['T2']}=={v['i']for v in data if v['q']=='2673'}=={28,48,49,73,99}
    assert [v['i']for v in data if v['q']=='2673'and 'M'in v['R2']]==[99]
    return dict(all=group(data),DK=group(dk),fallback=group(ex),strategy=strategies,common=match,
        matched=by_analogy(matched),total=by_analogy(dk),changes={k:paired(g)for k,g in [('all',data),('DK',dk),('fallback',ex)]})

def details():
    raw=cases(); gen=rows(R/'blind1/authored.jsonl')
    def verify(i,keys):
        t=raw[i-1]
        p={'旧稿':t['R0'],'两题联系':(t['link']or{}).get('bridge'),'数学提示':t['math'],'下一问':t['ask'],
           '生成正文':gen[i-1]['body'],'第一版备课':t['T2']}
        for k,f in keys.items():assert f in p[k],(i,k,f)
        return dict(i=i,quote=keys)
    return [
      verify(40,{'旧稿':'你当时做对了，用的是“底×高”这个公式。'}),
      verify(17,{'两题联系':'都要检查小图形拼成的大图形','生成正文':'上次数长方形时，我们检查了小图形拼成的大图形'}),
      verify(42,{'数学提示':'分出去的部分恰好能按人数平分','生成正文':'分出去30块，请逐一算30除以这些数，哪个余数是5？'}),
      verify(78,{'两题联系':'每袋最多10盒，装2盒和10盒','生成正文':'（1,11）和（11,1）算同一种'}),
      verify(99,{'数学提示':'用同一根木条作底，面积要看另一组对边之间的垂直距离','第一版备课':'另一组对边之间的垂直距离',
                 '生成正文':'底是同一木条，高是另一组对边间的垂直距离'}),
      verify(66,{'两题联系':'两题都有垂直关系，这次要用它来给底和高配对','生成正文':'两题都靠垂直关系找高'}),
      verify(69,{'下一问':'如果用时2分钟的先加','生成正文':'第一辆的6分钟会被算几次？'})]

def ids_text(people):
    return '、'.join(map(str,people))or'无'

def page(s,examples):
    doc=['# DeepSeek 看到了什么，改写时又出了哪些错',
        '这项补查沿保存的请求和回复核对全部 128 人。计数使用第一轮冻结的逐人证据判读，第二轮结果不回写本页。它解释材料产生的过程，没有重新训练、打分或随机分配教学策略。',
        '## 先看旧示范是怎么来的',
        '旧版的 128 次写稿任务只给了部署时的公开消息，含当前题、可见学情、预测诊断和教学策略。逐条与真实训练包核对，写稿请求没有专家原文，也没有只给 Qwen 教师的备课段。提示已经写了“不猜测学生的具体解法”和“不直接给最终答案”。',
        '115 份 DeepSeek 回复完整结束后被采用。13 份返回长度受限，改用专家稿，连同 115 份一起保留在总表中。教师一侧仍另有专家参考片段。两类途径不能混为同一份文本。本次受约束重写则读到了待改旧稿和经整理的数学提示。它们都可能带错，不能保证照着改就对。',
        '## 同一个人前后是否还出现同类问题']
    for key,title in [('all','全部 128 人'),('DK','原示范确由 DeepSeek 写的 115 人'),('fallback','原示范为专家回退的 13 人')]:
        doc+=['### '+title,tab(['类型','原稿有','改写有','原稿有、改写无','前后都有','原稿无、改写有','均无'],
           [[METRICS[t],len(v['old'])+len(v['both']),len(v['new'])+len(v['both']),len(v['old']),len(v['both']),len(v['new']),len(v['neither'])]for t,v in s['changes'][key].items()])]
    m=s['changes']['all']['M']; a=s['changes']['all']['A']
    doc+=[f"数学问题前后都标出的有 {ids_text(m['both'])} 号。原稿没有标出、改写后标出的有 {ids_text(m['new'])} 号。代答新增 {ids_text(a['new'])} 号。两次都有不代表句子相同。新标出也可能是把原来不确定的话改成断言。第 83 人从‘很可能’变成断言有些路口不可达。第 69 人‘第一辆’可能指原题列出的第一辆，也可能指新排队首位。按排序后首车判为错，排除该争议，新增明确数学问题仍有 {len(m['new'])-1} 人。",
       '## 改写时可以逐字定位的差别',
       tab(['编号','输入中已经有的内容','改写正文出现的内容','问题'],
           [[v['i'],' / '.join(x for k,x in v['quote'].items()if k not in ('生成正文','第一版备课')),v['quote']['生成正文'],why]
             for v,why in zip(examples[1:],['数学关系写成学生做过的事。','已扣掉 5 块，不应再余 5。','旧稿中的 11 盒仍违反上限。','备课和写稿输入都用了错误的高度定义。','旧题求周长，无须找高。','排序后首辆车用 2 分钟。'],strict=True)]),
       '第 99 人是输入材料先有问题。固定一根木条作底，高指这条底到它的对边的垂直距离。这个模板在 2673 题的 5 份第一版备课中都写错了，5 份受约束示范中有 1 份也写错。第 42、78 人相反，输入有正确约束，同时附带有问题的旧稿。不能把重写失败一概归因给输入。没有互换输入的随机试验，以上只说明文本重合。',
       '## 哪一类旧稿尤其需要核对过去的做法',
       '以下只看确由 DeepSeek 写出的 115 份。一次外置预测对应一种策略，预测和策略无法分开归因。“无据做法”包括声称学生用过的方法、速度或具体错因，没有把一般数学方法计入。',
       tab(['指定策略','人数','当前题数','有图','无据做法','无据状态','数学错','代答','有据联系'],
           [[STRATEGY[k],v['n'],v['q'],v['picture'],v['P'],v['S'],v['M'],v['A'],v['L']]for k,v in s['strategy'].items()]),
       '同一题既有类比迁移也有其他策略的只有下表五道。人数少，题目和历史不同，保留分题数字比直接把差异归因给策略更合适。',
       tab(['题号','类比迁移中的无据做法','其他策略中的无据做法'],
           [[k]+[str(v[j]['P'])+' / '+str(v[j]['n']) for j in ('analog','rest')]for k,v in [('全 115 人',s['total']),('限五道同题',s['matched']),*s['common'].items()]]),
       '第 40 人原稿写“'+examples[0]['quote']['旧稿']+'” 学情只证明当次答对。保留类比时可以让公式归属于题目，改为“那道题可以用底乘高”。这既保留数学联系，也不替学生讲述过去的解题过程。',
       '这项结果适合决定先复核哪类句子。不能据此取消类比策略，也不能据此认定模型已经学会克制。此次没有用开发集选策略。',
       '[第一轮材料](repair01/第一轮结果.md) · [逐人查看](候选逐人对照.html) · [逐人来源散列](source_route01/trace.jsonl) · [计数与序号](source_route01/summary.json)']
    return render(R/'错误从哪来.md',doc)

def run(write=False):
    rec=trace();s=analyze(rec);ex=details()
    if write:D.mkdir()
    assert D.is_dir()
    data={'trace.jsonl':rec,'summary.json':s,'quotes.jsonl':ex}
    manifest=dict(source=sha(R/'source01/manifest.json'),first=sha(R/'repair01/round1.jsonl'),
        files={f:sha(HIST/f)for f in ['demo_source.jsonl','demo.jsonl','joint.jsonl','demo/jobs.json','demo_retry/jobs.json']},
        tasks=128,api=0,training=0)
    for k,v in data.items():
        if write:freeze(D,k,v)
        assert (rows if k.endswith('jsonl')else read)(D/k)==v
        manifest[k]=sha(D/k)
    manifest['article']=page(s,ex)
    if write:freeze(D,'manifest.json',manifest)
    assert read(D/'manifest.json')==manifest
    print('n',len(rec),'origins',s['DK']['n'],s['fallback']['n'],'eligible',s['matched'])
    return s

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('freeze','verify')
    run(sys.argv[1]=='freeze')
