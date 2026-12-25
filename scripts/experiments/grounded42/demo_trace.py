"""Trace both old readings to the CE target, the online sample and each visible position."""
from collections import Counter
import sys
import math
from . import R, J, SRC, START, TEACHER, EOS, read, rows, sha, dump, lines, inputs, fixture, qid, card
from .probe import span
from .adapt import E
from ..tutor_harness20.design import ids, encode, tokenizer

LEGACY=R.parent/'tutor_demo_history20_20261220_r1'


def verified(p, file):
    assert sha(p/file)==read(p/'verified.json')['files'][file]
    return rows(p/file)


def load_job(p):
    verified=read(p/'verified.json')
    assert verified['teacher']==TEACHER and verified['start']==START and verified['steps']==32 and verified['n']==140
    returned=read(p/'returned.json')
    for v in ('result/rollouts.jsonl','result/steps.jsonl'):
        assert sha(p/v)==returned['files'][v]
    assert all(x['updated'] and x['grad']>0 and x['batch']==i for i,x in enumerate(rows(p/'result/steps.jsonl'),1))
    return rows(p/'result/rollouts.jsonl')


def trace(s, quote, main, ce):
    goal=ids(s)+[EOS]
    assert main['gold']==ce['tokens']==goal and main['keep']==ce['keep']==[1]*len(goal)
    assert math.isclose(main['weight'],.5,abs_tol=3e-8) and len(main['ce_gradient'])==len(ce['ce_gradient'])==len(goal)
    assert s.count(quote)==1
    a=s.index(quote)
    part=span(goal[:-1],s,a,a+len(quote))
    left,right=part['start'],part['end']
    result=dict(text=quote,start=left+1,end=right,coverage=part['coverage'],n=right-left,
                preceding_index=len(main['prompt'])+left-1)
    for tag,roll in [('joint',main),('ce',ce)]:
        g=roll['ce_gradient'][left:right]
        assert len(g)==right-left and all(math.isfinite(v) for v in g)
        result[tag]=dict(active=sum(v>0 for v in g),min=min(g),max=max(g))
    return result


def build():
    a,b,_=inputs()
    revised=fixture('clean')
    short=fixture('trim')
    seen=verified(LEGACY/'cross01','joint.jsonl')
    issues=verified(LEGACY/'examples02','review.jsonl')
    assert [v['i'] for v in seen]==[i for i,(x,y) in enumerate(zip(a,b,strict=True),1) if x['content']!=y['content']]
    assert len(seen)==115 and all(x['content']==b[x['i']-1]['content'] for x in seen)
    assert [x['i'] for x in issues]==[z['i'] for z in seen if z['procedure']=='AA'] and len(issues)==17
    tagged={t['i']:t for t in issues}
    pos=E/'boundaries.jsonl'
    assert sha(pos)==read(E/'locked.json')['boundaries']
    tape=R/'targets/review.jsonl'
    assert sha(tape)==read(R/'targets/clean.json')['full_review']
    group={'b':J/'b02','rawce':R/'rawce_fit01','clean':R/'clean_fit01','cleance':R/'cleance_fit01'}
    values={k:load_job(p) for k,p in group.items()}
    bind={k:sha(p/'result/rollouts.jsonl') for k,p in group.items()}
    answers=[]
    for i,(old,cur,tr,mark,review) in enumerate(zip(b,revised,short,rows(pos),rows(tape),strict=True),1):
        rolls={k:v[i-1] for k,v in values.items()}
        assert all(v['id']==old['id']==cur['id']==mark['id']==review['id'] for v in rolls.values())
        assert mark['i']==i==review['i'] and old['content']==review['old'] and cur['content']==review['content']
        assert all(v['prompt']==encode(old['public']) for v in rolls.values())
        assert rolls['b']['teacher']==rolls['clean']['teacher']==encode(old['teacher'])
        assert rolls['b']['gold']==rolls['rawce']['tokens']==ids(old['content'])+[EOS]
        assert rolls['clean']['gold']==rolls['cleance']['tokens']==ids(cur['content'])+[EOS]
        if i not in tagged:continue
        case=tagged[i]
        assert qid(cur)==case['qid'] and not case['used_for_training']
        oldq=case['previous']
        history=[h for h in card(cur)['可引用历史'] if h.startswith('['+oldq['num']+']\n') and h.endswith(oldq['outcome'])]
        assert history
        item=trace(old['content'],case['excerpt'],rolls['b'],rolls['rawce'])
        for v in [old['public'],old['teacher'],cur['content']]:
            assert item['text'] not in str(v)
        roll=rolls['clean']
        assert tokenizer().decode(roll['tokens'],skip_special_tokens=False)==roll['response']
        sample=dict(start=roll['response'].split('。')[0][:115],risk=mark['risk'],note=mark['note'])
        assert len(roll['kl_gradient'])==len(roll['tokens'])
        if mark['bad']:
            m=mark['bad'];l,r=m['start'],m['end']
            assert m['token_ids']==roll['tokens'][l:r]
            sample['position']=dict(words=m['fragment'],start=l+1,end=r,n=r-l,active=sum(v>0 for v in roll['kl_gradient'][l:r]))
        assert sorted(set(roll['keep']))==[1]
        answers.append(dict(i=i,current=case['qid'],prior=oldq['num'],record=oldq['outcome'],source=history,
               original=item,batch=1+(i-1)//4,old_target=old['content'],in_short=item['text'] in tr['content'],
               edit=review['action'],first=review['visible'],reason=review['reason'],target=cur['content'],
               ce_active=sum(v>0 for v in roll['ce_gradient']),ce_total=len(roll['gold']),online=sample))
    assert len(answers)==17
    stats=dict(people=128,original_replaced=len(seen),both=len(answers),tokens=sum(x['original']['n'] for x in answers),
        original={k:sum(x['original'][k]['active'] for x in answers) for k in ['joint','ce']},
        active_revised=sum(x['ce_active'] for x in answers),total_revised=sum(x['ce_total'] for x in answers),
        short=sum(x['in_short'] for x in answers),risk=dict(Counter(x['online']['risk'] for x in answers)),
        actions=dict(Counter(x['edit'] for x in answers)),rollouts=bind,markers=sha(pos),edits=sha(tape),
        origin=sha(LEGACY/'cross01/joint.jsonl'),cases=sha(LEGACY/'examples02/review.jsonl'),source=sha(SRC/'demo_trace.py'),
        api=0,new_updates=0)
    return answers,stats


def main(name):
    assert name.isalnum()
    answers,t=build()
    path=R/name
    path.mkdir()
    lines(path/'positions.jsonl',answers)
    u=next(x for x in answers if x['i']==72)
    x=u['original'];y=u['online']['position']
    report=['# 17 句旧示范究竟教给模型什么',
       f"训练的 128 人里，115 份用了旧版 DeepSeek 改写。两次 AI 阅读都认为其中 17 份断言了没记录的解题动作或具体错因。我逐行对回旧稿的两个训练包。17 句覆盖了 {t['tokens']} 个词元，只学旧稿时有 {t['original']['ce']} 个、旧稿加 OPSD 时有 {t['original']['joint']} 个出现了来自示范的非零直接梯度。它们确实参与了教学。",
       f"修订稿里这 17 段原话均已消失，17 人新目标连同结束标志的 {t['total_revised']} 个位置里有 {t['active_revised']} 个出现了非零 CE 梯度。等总长度的旧稿截短对照仍保留 {t['short']} 段原话。仅靠截短很难处理这类问题。原句不出现也不能排除近义说法。",
       '## 为什么删掉一句，模型还有可能自己写出来',
       '训练第 72 人，旧题 187 问在 7、5、3 里挑五个数能不能凑出 30。五个奇数之和一定是奇数，答案是否定的。孩子答对了，没留下证明。当前题 1840 问能被 3 整除的四位数。',
       f"1. 旧稿的“{x['text']}”位于示范第 {x['start']} 到 {x['end']} 个词元。它断定孩子之前用了奇偶性。",
       '2. 这次直接给模型学的正文是“'+u['target']+'”',
       '3. 模型先自己写出的开头是“'+u['online']['start']+'”。这又编出了具体操作，而且五个奇数根本凑不出 30。',
       f"4. 这段自写稿进入在线蒸馏。“{y['words']}”在第 {y['start']} 到 {y['end']} 个位置，其中 {y['active']} 个位置有直接 KL 梯度。梯度非零只能说明有监督，要看它压低还是抬高了这个说法，还需比较同一前文下的概率。",
       '模型是在第 18 批更新前采样的，此时还没用这一条新稿做本轮第 18 次更新。420 人起点早已接触过这个人，前 17 批也已经改变了模型。不能用这条训练采样评价最终导师的开发集表现。',
       '## 全部原话与实际改稿',
       '位置从 1 开始。表中的范围是覆盖引文的词元，边界可能多含一个相邻标点或字。最后一列是这批训练更新前，学生模型自写稿首处有把握的证据问题。未检出和存疑分开保留，不能把它当成逐字模仿率。','',
       '|训练行|旧题和记录|旧示范里的原话|旧稿位置|截短仍有|修订训练目标|本次更新前的自写片段|','|---:|---|---|---:|---|---|---|']
    for v in answers:
        z=v['original'];s=v['online']
        last=s['risk']+('，'+s['position']['words'] if 'position' in s else '')
        report.append('|'+str(v['i'])+'|'+v['prior']+' '+v['record']+'|'+z['text']+f"|{z['start']}–{z['end']}|"+('是' if v['in_short'] else '否')+'|'+v['target'].replace('|','｜').replace('\n',' ')+'|'+last+'|')
    report+=['','[全部位置和原文](positions.jsonl) · [核对摘要](verified.json) · [先前两次阅读](../../tutor_demo_history20_20261220_r1/结果.md) · [教学示范与实际前文](../一份示范怎么用.md)']
    f=path/'17句的监督位置.md'
    f.write_text('\n\n'.join(report[:11])+'\n'+'\n'.join(report[11:])+'\n','utf8')
    t.update(report=sha(f),records=sha(path/'positions.jsonl'))
    dump(path/'verified.json',t)
    print({k:t[k] for k in list(t)[:10]})
if __name__=='__main__':main(sys.argv[1])
