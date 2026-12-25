"""Supplement: check only the 128 matched learners in the archived two 420-person runs.
Do not score new text or infer that exposure caused behavior. No model or network call.
"""
from . import *
from .anchors import anchors, normalize, locate, sentence, match
from .overlap import MATCH
from .appendix import render, tab, NAMES
import math, sys, tarfile

FIRST=MATCH.parents[1]/'sft420'
SECOND=G/'uniform'
PLAN=R/'起点材料补查说明.md'
D=R/'lineage01'
def norm(txt):return normalize(txt)[0]

def load_original(folder,arm,entry):
    log=folder/'rollouts.jsonl'
    config=read(folder/'config.json');scores=read(folder/'verified.json')
    step=rows(folder/'steps.jsonl')
    assert config['mode']=='formal'and config['arm']==arm==scores['name']
    assert config['seed']==42 and config['batch']==4 and config['lr']==5e-5
    assert len(step)==scores['updates']==105 and scores['train']==420 and scores['updated']==196
    assert all(z['batch']==j and z['updated'] and z['active_groups']==4 and z['base_equal'] and z['grad']>0
               for j,z in enumerate(step,1))
    assert sha(folder/'adapter/adapter_model.safetensors')==scores['adapter']
    assert config['pin']==sha(MATCH/'manifest.json')
    assert read(MATCH/'manifest.json')['hashes']['sft420']==sha(MATCH/'sft420.jsonl')
    bundle=read(folder.parent/'bundle.json')
    assert config['entry']==bundle['entry'] and bundle['sha256']==sha(folder.parent/'train.tgz')
    with tarfile.open(folder.parent/'train.tgz') as tf:
        root='scripts/experiments/study_cards/'
        for name,expected in [('inputs/sft420.jsonl',sha(MATCH/'sft420.jsonl')),
                              (root+'content_opsd.py',config['code']['content_opsd.py']),
                              (root+entry,config['entry'])]:
            body=tf.extractfile(name).read()
            assert hashlib.sha256(body).hexdigest()==expected
            if name.endswith('content_opsd.py'):
                assert b'prompt + response[:-1]'in body and b'logits_to_keep=len(response)'in body
        if arm=='sft420':
            assert b'if arm in ("sft", "sft420")'in body and b'cross_entropy(x.float(), y)'in body
        else:
            assert b'if arm == "route" else torch.ones_like(ce)' in body
            assert config['first']==8 and config['weights']==[3,1]and config['ce']==0.5
    logged=rows(log)
    assert len(logged)==len(set(config['ids']))==420 and [x['id']for x in logged]==config['ids']
    meta={name:sha(folder/name)for name in ('config.json','verified.json','steps.jsonl','rollouts.jsonl')}
    meta.update(bundle=bundle['sha256'],entry=config['entry'],adapter=scores['adapter'],base=config['base'])
    if arm=='sft420':
        for num,s in enumerate(step):
            assert len(s['direct_grad'])==len(logged[4*num]['tokens'])
            assert all(math.isfinite(g) and g>0 for g in s['direct_grad'])
    return logged,step,meta

def mark(target,m,arm,teacher,joint,first,order):
    # Compare both the shortest localized string and the sentence containing it.
    # A short or substituted phrase alone is never counted as a recovered sentence.
    q=m['quote']; phrase=norm(q);line=m['sentence']['text']
    assert phrase and phrase in norm(line)
    answer=dict(tag=m['tag'],quote=q,line=line,short=len(phrase)<6,
        source=arm,part=m['chars'],in_ce=phrase in norm(target),in_teacher=phrase in norm(teacher),
        line_in_ce=norm(line) in norm(target),line_in_teacher=norm(line) in norm(teacher))
    if answer['in_ce']:
        # Guard against repeated substrings referring to a different place in the source.
        hit=match(target,m['tag'],line if answer['line_in_ce'] else q,joint)
        if answer['line_in_ce']:
            span=hit['quote']
            assert norm(span)==norm(line)
            u,v=locate(span,q)
            left=hit['chars'][0]+u;right=hit['chars'][0]+v
        else:left,right=hit['chars']
        assert norm(target[left:right])==phrase
        from ..tutor_harness20.design import tokenizer
        enc=tokenizer().encode(target,add_special_tokens=False)
        indices=[j for j,(a,b) in enumerate(enc.offsets) if b>left and a<right]
        assert enc.ids+[151645]==joint['gold']==first['tokens'] and indices
        assert indices==list(range(indices[0],indices[-1]+1))
        g=[joint['ce_gradient'][j]for j in indices]
        assert all(v>0 and math.isfinite(v)for v in g)
        answer.update(ce=[indices[0],1+indices[-1]],logit=[len(joint['prompt'])-1+indices[0],
                    len(joint['prompt'])+indices[-1]],chars=[left,right],context=target[max(0,left-40):right+38],
                    positive_joint=len(g),first_sampled=order%4==0,
                    mask_zero=sum(joint['keep'][j]==0 for j in indices))
    assert not answer['line_in_ce'] or answer['in_ce']
    assert not answer['line_in_teacher'] or answer['in_teacher']
    return answer

def collect():
    ref=read(R/'replay01/manifest.json')
    before,s1,source1=load_original(FIRST,'sft420','plan_a/train.py')
    after,s2,source2=load_original(SECOND,'uniform','grounded_opd/run.py')
    base=read(SECOND/'config.json')
    assert source1['base']==source2['base']
    assert ref['old_teacher']==source1['adapter']==base['parent']
    assert ref['old_start']==source2['adapter']
    assert sha(G/'panel01/train.jsonl')==read(G/'bundle.json')['train']
    assert sha(R/'repair01/round1.jsonl')==read(R/'repair01/manifest.json')['round1']
    byid={y['id']:n for n,y in enumerate(after)}
    orig={x['id']:x for x in rows(MATCH/'sft420.jsonl')}
    joint={x['id']:x for x in rows(G/'panel01/train.jsonl')}
    assert len(byid)==len(orig)==len(joint)==420 and set(byid)==set(orig)==set(joint)
    assert all(t['id']==u['id'] and t['prompt']==u['prompt'] and t['tokens']==u['gold']
               for t,u in zip(before,after,strict=True))
    data=cases()
    prior=rows(R/'repair01/round1.jsonl')
    spans=anchors({r['i']:r for r in prior})
    detail=[]
    for x,r,c,old in zip(data,spans,prior,rows(FIT),strict=True):
        uid=x['id'];num=byid[uid];y=orig[uid]; z=joint[uid]; a=before[num];b=after[num]
        assert x['i']==r['i']==c['i'] and old['id']==uid==y['id']==z['id']==a['id']==b['id']
        assert y['public']==z['public'] and y['content']==z['content']
        assert section(z)==section(old)==x['T0']
        assert a['prompt']==b['prompt']==encode(y['public'])
        assert a['tokens']==b['gold']==ids(y['content'])+[151645]
        assert b['teacher']==encode(z['teacher'])and len(a['prompt'])+len(a['tokens'])<=32768
        assert len(b['keep'])==len(b['ce_gradient'])==len(b['gold'])
        assert all(math.isfinite(v) and v>0 for v in b['ce_gradient'])
        assert abs(b['weight']-.5)<1e-6 and math.isfinite(a['loss']) and a['loss']>0
        p=dict(i=x['i'],q=x['q'],source=x['source'],row=num+1,batch=num//4+1,position=num%4+1,
               public_equal=old['public']==y['public'],teacher_suffix_equal=section(z)==x['T0'],
               original_target=digest(y['content']),direct_first=num%4==0,
               orig_ce=len(a['tokens']),r0_equal=y['content']==x['R0'],joint_ce=len(b['ce_gradient']),
               original_masked=b['keep'].count(0),original17='original17' in r)
        for arm in ['R0','T0']:
            p[arm]=[mark(y['content'],m,arm,x['T0'],b,a,num)for m in r[arm]]
            if arm=='T0':assert all(t['line_in_teacher'] for t in p[arm])
        detail.append(p)
    assert [t['i'] for t in detail if not t['public_equal']]==[43]
    return detail,dict(first=source1,second=source2,panel=sha(G/'panel01/train.jsonl'),
        dataset=sha(MATCH/'sft420.jsonl'),input=sha(R/'source01/cases.jsonl'),labels=sha(R/'repair01/round1.jsonl'),
        trace=sha(R/'replay01/manifest.json'),plan=sha(PLAN))
def summarize(v):
    import re
    def scope(arm,tags):
        eligible=[(r['i'],m)for r in v for m in r[arm] if m['tag']in tags]
        kept=[(i,m)for i,m in eligible if m['line_in_ce']]
        positions={(i,j)for i,m in kept for j in range(*m['ce'])}
        logged={(i,j)for i,m in kept if m['first_sampled']for j in range(*m['ce'])}
        return dict(people=len({i for i,m in eligible}),quotes=len(eligible),match=sum(m['in_ce']for i,m in eligible),
              short=sum(m['short']for i,m in eligible),sentence=len(kept),ids=sorted({i for i,m in kept}),
              dk_ids=sorted({i for i,m in kept if v[i-1]['source']=='DK'}),
              first_recorded=sorted({i for i,j in logged}),first_positions=len(logged),joint_positions=len(positions),
              teacher_lines=sum(m['line_in_teacher']for i,m in eligible))
    seen={arm:{tags:scope(arm,tags)for tags in ['P','S','M','A','H','I','V','PSM']}for arm in ['R0','T0']}
    special=[dict(i=t['i'],q=t['q'],**m)for t in v for m in t['T0']if m['tag']=='P']
    for m in special:m['speed']=bool(re.search(r'一眼|很快|一下子|快速',m['line']))
    assert len(special)==len(seen['T0']['P']['ids'])==24
    other=[dict(i=t['i'],**m)for t in v for k in ('R0','T0')for m in t[k]
           if (m['in_ce']and not m['line_in_ce'])or (k=='T0'and not m['line_in_ce'])]
    assert {(m['i'],m['source'],m['tag']) for m in other}=={(56,'T0','M'),(27,'R0','A'),(50,'T0','I'),(118,'R0','I')}
    assert all(t['r0_equal']==(t['source']=='expert') for t in v)
    return dict(n=len(v),first_rows=sum(t['direct_first']for t in v),seen=seen,illustrations=special,
                only_speed=[m['i']for m in special if m['speed']],outside=other,
                mask_did_not_suppress=sum(t['original_masked']for t in v),
                same_target=[t['i']for t in v if t['r0_equal']],same_public=sum(t['public_equal']for t in v),
                matching_note=sum(t['teacher_suffix_equal']for t in v),joint_ce=sum(t['joint_ce']for t in v))

def page(v,d,src):
    def link(i,k):return '[第 %d 人](逐人对照.html#%d-%d)'%(i,i,int(k=='T0'))
    def show(a,g):
        s=d['seen'][a][g]
        return [('旧备课'if a=='T0'else'旧示范'),NAMES[g],s['people'],s['quotes'],s['match'],s['sentence'],
                 len(s['ids']),s['joint_positions'],len(s['first_recorded']),s['first_positions']]
    p=d['seen']['T0']['P'];rp=d['seen']['R0']['P']
    lines=['# 这些话在 3.191 起点以前教过吗',
      f"**是。** 这批 128 人有 {p['people']} 人的旧备课含无据的过程、速度或具体错因。逐句追到前两轮，{p['sentence']} 处对应的原句都在当时供模型模仿的答案里。第二轮还把这些话放进教师提示。仅把最后 128 人续训材料修好，不能证明模型已经忘掉这些说法。",
      '这项检查只回放已有训练日志。原训练分别为 420 人 SFT、同一批 420 人的 SFT 加 EPI-OPSD，后者的开发集 Content 是历史记录 3.191，KL 开头八个位置三倍。只跟踪后来抽出的固定 128 人。锚点来自第一轮核验，未按后来模型给的意见调整。这里不读取开发回复，也不估计其他 292 人的错误率。',
      '## 两个真实例子',
      f"{link(42,'T0')}的旧备课写着“刚刚看到你在[1117]题里很快就算出了‘21÷5’的商和余数”。卡上有题目和正误，没有速度。前两轮的示范都要求模型学习这句话，第二轮还把它放在冻结教师看到的示范片段里。修订稿删掉了“很快”。这次并没有重训前两轮。",
      f"{link(57,'T0')}的旧备课说“你在[771]题里用方程解决倍数问题”，旧示范另写“能正确设未知数列方程”。题目要求列方程且记录答对，不能据此看见学生实际设了什么。新备课只写当次答对、两题如何表示同一个量，再问每人 5 个还差 1 个时怎样用人数表示草莓数。两处话的意思相近，但不能按相同文字计算。",
      '## 分开核对同一人的文字与梯度',
      tab(['来自','标记','涉及人','定位片段','片段重现数','含片段的整句重现数','整句重现人数','第二轮有梯度位置','首轮有梯度日志人数','首轮有梯度日志位置'],
          [show(a,g)for a in ('T0','R0')for g in ['P','S','M','A','H','I','V','PSM']]),
      '整句重现要求同人同题，去掉空白、星号和数学排版用的美元符后连续相同。每类至少定位一处，并非全文所有风险位置。梯度位置只数整句已找到的定位片段，不数整句，按人和词元位置去重。不同类可重合，不能累加。备课中某句的前后文可能被删减，匹配不自动等于专家原文也犯了同样的错误。',
      f"只取含“一眼”“很快”“一下子”或“快速”的已定位句，仍有 {len(d['only_speed'])} 人。全部 {p['people']} 人还包括预设本题错误的说法，例如第 56 人“在哪一步数错位置”、第 114 人“是哪一步算快了”。不能把全部人数都解释成虚构历史解法。第 56 人额外一条数学提示只在备课开头出现，指的是与参考段的位序冲突。第 50 人的图形提示也只在备课提示中出现。第 27 人的短算式和第 118 人的垂直关系虽相同，但所在句不同。上述四处均未按整句重现计算。",
      f"旧示范 115 份 DeepSeek、13 份专家回退。与两轮 420 人实际标签全文相同的有 {len(d['same_target'])} 份。旧示范涉及无据过程的 {rp['people']} 人中，能将登记的原句追到先前示范的有 {len(rp['ids'])} 人，均为回退稿。不能把教师端的 {p['people']} 人说成是 DeepSeek 照抄。前后表达不同也不表示以前没有教过相似说法。",
      '## 按人可回查的 24 句',
      tab(['打开旧备课','当前题','在旧专家稿定位到的句子','定位片段','正文词元范围','实际预测位置','第一轮是否留该人梯度','第二轮正梯度位置数'],
           [[link(x['i'],'T0'),x['q'],x['line'],x['quote'],'[%s, %s)'%tuple(x['ce']),'[%s, %s)'%tuple(x['logit']),
             '是'if x['first_sampled']else'否',x['positive_joint']] for x in d['illustrations']]),
      '## 证据范围',
      f"核对两批 420 人顺序、真实提示和示范词元。固定 128 人的两轮 CE 标签一致，均含一次结束符，共 {d['joint_ce']:,} 个位置。后续旧包与这两轮的公开输入有 {d['same_public']} 人相同，第 43 人卡片有差别。只比较追加在公开输入后的备课文字，{d['matching_note']} 人完全相同。两轮各更新 105 步。第一轮每四人只保存第一人的直接梯度，固定 128 人中留下 {d['first_rows']} 人。表中没有保存的不作零梯度处理。",
      f"标签起点是公开提示最后一个输出位置。区间从 0 起，包含左端、不含右端。第二轮实际入口为 uniform，代码在该分支使用全 1 的 CE 掩码。虽然日志中还有一列供另一分支使用的 keep，本批 128 人有 {d['mask_did_not_suppress']:,} 个位置取零，这些位置仍实测有非零直接梯度。不能按 keep 为零推断原稿没被学。首轮只在有日志时确认非零，{p['first_positions']} 个位置来自 {len(p['first_recorded'])} 人。第二轮全部 {p['joint_positions']} 个位置有非零直接梯度，无法据此认定模型已记住或会在新题复述。教师条件没有对应的逐字 CE 标签。",
      '第一轮、第二轮权重 SHA-256 分别为 '+src['first']['adapter']+'、'+src['second']['adapter']+'。与此后 128 人同配方等权组的固定教师和学生起点逐项相同。这里只追溯哪些文字受过监督，不能由此判断模型说错的具体原因。',
      '[核查前说明](起点材料补查说明.md) · [128 人明细](lineage01/people.jsonl) · [证据散列](lineage01/manifest.json) · [旧题交集](哪些旧题也在开发集.md) · [首轮结果](repair01/第一轮结果.md)']
    return render(R/'起点以前学过什么.md',lines)

def run(write=False):
    if write:D.mkdir()
    assert D.is_dir()
    v,src=collect()
    d=summarize(v)
    summary=dict(info=src,script=sha(SRC/'lineage.py'),report=page(v,d,src))
    for name,data in [('people.jsonl',v),('summary.json',d)]:
        if not write:assert (D/name).exists()
        summary[name]=freeze(D,name,data)
    if not write:assert (D/'manifest.json').exists()
    freeze(D,'manifest.json',summary)
    return d
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('freeze','verify')
    s=run(sys.argv[1]=='freeze')
    print(s['seen']['T0']['P'],s['first_rows'],s['mask_did_not_suppress'])
