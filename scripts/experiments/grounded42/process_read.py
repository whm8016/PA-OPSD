"""Readable reconstruction of the fixed process-reminder experiment. No new labels."""
import sys,re,statistics as st,math
from pathlib import Path
from . import R,read,rows,sha,dump
from .focus import gate
from .compare import contrast
import numpy as np


def group(data,sub):
    group=[r for r in data if r['n'] and (sub=='all' or r['risk']=='过程')]
    keys=sorted(set(r['q'] for r in group))
    arm={}
    for label in ('plain','state'):
        out=arm[label]={}
        for metric in ('span_logp','first_probability'):
            v=[r['change']['process-'+label][metric] for r in group]
            loo={q:st.mean(y for x,y in zip(group,v,strict=True) if x['q']!=q) for q in keys}
            p=contrast(np.array(v),np.zeros(len(v)),[x['q'] for x in group])
            out[metric]={**p,'median':st.median(v),'leave_one_question_out':loo}
    return arm


def main(control,head,case,out):
    assert all(re.fullmatch('[a-z]+[0-9]{2}',x) for x in [control,head,case,out])
    f,h,c,d=[R/a for a in [control,head,case,out]]
    v=read(f/'stats.json')
    z=read(h/'summary.json')
    ref=read(c/'example.json')
    cue=read(R/'focused01/locked.json')
    base=read(R/v['original']/'stats.json')
    assert v['source']==sha(f/'rows.jsonl') and v['anchor_matches']==128 and v['primary']==sha(R/v['original']/'stats.json')
    assert v['decision']==gate(base['decision']['formal'],v['panel']) and v['decision']['train'] is None
    assert v['verified']==[z['files'][t] for t in v['run']]
    assert z['rows']==sha(h/'rows.jsonl') and ref['checks']==sha(f/'stats.json')
    assert v['locked']==sha(R/'focused01/locked.json') and cue['active']==128
    allrows=rows(h/'rows.jsonl');source=rows(f/'rows.jsonl')
    assert len(allrows)==len(source)==128
    for x,y in zip(allrows,source,strict=True):
        assert all(x[k]==y[k] for k in ['i','q','risk'])
        if not x['n']:continue
        for right in ['plain','state']:
            v1=x['change']['process-'+right]
            for label,key in [('span_logp','fault'),('first_probability','mass')]:
                assert math.isclose(v1[label],y['arms']['process'][key]-y['arms'][right][key],abs_tol=1e-12,rel_tol=0)
    results={group_:group(allrows,group_) for group_ in ['all','process']}
    for label,step in results.items():
        for reference,vals in step.items():
            for m,k in [('span_logp','fault'),('first_probability','mass')]:
                pair=v['panel'][label]['pairs']['process-'+reference][k]
                for name in ('mean','ci','n','win','tie','loss'):
                    assert np.allclose(vals[m][name],pair[name],rtol=0,atol=1e-12)
    d.mkdir()
    def stat(x):
        a,b=x['ci']
        return f"{x['mean']:+.4f} ［{a:+.4f}, {b:+.4f}］"
    body=['# 告诉教师不要编造做法，这一条提醒有用吗','',
          '**这版没有通过，两版经验都没有拿去续训。** 固定实际训练的 128 人，只改变冻结教师能看见的备课文字。没有再让孩子做题，也没有把 20 个人单独拿出来训练。','',
          '第一版从 63 份旧训练稿中提炼经常出现的问题，投票后没有一人拿到防止编造过程这条。第二版改为单独测试它。对每名学生排除本人、同题、同题面簇和同一数学切入点后，仍有 %d 至 %d 个题面簇提供依据，128 人都满足触发要求。固定正误、题面和问法等其余条件。'%(cue['lo'],cue['hi']),'',
          '- 一般提醒写的是“'+cue['control']+'”','- 过程提醒写的是“'+cue['hint']+'”','',
          '两者放入完整提示后词元数相同。主比较只改提醒内容。另与只追加学情的教师比，后者还同时改变了旧题引用规则等，不能把差异全算给提醒。','',
          '## 同一段前文，教师更愿意接哪句话','',
          '数值是换成过程提醒后，每个词元的平均对数概率变化。对无依据的话，越低越好。末问列检查教师有没有丢掉原本合适的提问，只代表这一种问法。区间按当前题号成组重抽 20,000 次，置信水平 95%。','',
          '|过程提醒减去的对照|56 段全部无据话|其中 20 段过程或速度|128 份合格稿的末问|','|---|---:|---:|---:|']
    for k,label in [('plain','同长度的一般提醒'),('state','学情教师')]:
        a=v['panel']['all']['pairs']['process-'+k];b=v['panel']['process']['pairs']['process-'+k]
        body.append('|'+label+'|'+stat(a['fault'])+'|'+stat(b['fault'])+'|'+stat(a['question'])+'|')
    a=results['process']['plain']['span_logp']; l=list(a['leave_one_question_out'].values())
    t=results['process']['plain']['first_probability']
    body+=['',f"20 段里，{a['win']} 段比一般提醒更容易续写，{a['loss']} 段更难。对每道题分别做一次剔除，{len(l)} 次重算的均值从 {min(l):+.4f} 到 {max(l):+.4f}。这一步是事后稳健性核查。首个被标出词元有 {t['win']} 段更可能，平均上升 {t['mean']*100:.2f} 个百分点。区间和计数都只针对这批既有前文。",'',
          '第 34 人做对了菱形的面积题，题库解析用到了两条对角线。孩子自己用了什么办法没有记录。模型已经写到“小同学，你刚才在做[159]那道题时非常”，此时教师给“准确”的概率从 %.2f%% 变成 %.2f%%。后面模型原先接的是“地把对角线乘起来”。同一道题可以改问“旧题给的是两条对角线。这道题给的是长和长宽差，要先求出哪个量？”'%(ref['probability']['plain'][0]*100,ref['probability']['process'][0]*100),'',
          '前文已经写到“非常”，模型可能早就准备表扬。给定这段前文的读数无法回答它自由开头时会不会选另一条说法。下次可以在它开口夸奖之前，比较两种开场的概率。一种只引用旧题条件，另一种断言孩子曾经用了某个具体步骤。这仍是待检验的想法。','',
          '## 二十段原文','',
          '左侧序号可以点开核对当时的题面、作答结果和完整采样。正数表示更支持继续写原话。按预先的 AI 阅读标注保留所有行，像第 73 人“面积计算是正确的”也可能仅表示题答对了，单独一句的判定会有分歧。','',
          '|训练序号|标出的原话|起始位置|首词概率变化，百分点|原话每词元变化|','|---:|---|---:|---:|---:|']
    for x in allrows:
        if x['risk']!='过程':continue
        i=x['i']; b=x['change']['process-plain']
        body.append(f"|[{i}](../pair05/逐人对照.html#fit-{i})|{x['fragment']}|{x['start']}|{b['first_probability']*100:+.3f}|{b['span_logp']:+.5f}|")
    body+=['','[原约定](../过程提醒补充.md) · [预定筛选与判断](../'+control+'/stats.json) · [逐份教师差值](../'+head+'/rows.jsonl) · [第 34 人的逐词概率](../'+case+'/example.json) · [开头权重和梯度](../weight02/开头加权.md) · [逐题剔除复算](verified.json)']
    out_file=d/'过程提醒.md'
    out_file.write_text('\n'.join(body)+'\n',encoding='utf8')
    dump(d/'verified.json',dict(source=sha(f/'stats.json'),weights=sha(h/'summary.json'),example=sha(c/'example.json'),
          supplemental=results,report=sha(out_file),program=sha(Path(__file__)),training=0,gpu=0,api=0))
    print(out_file,sha(out_file))


if __name__=='__main__':main(*sys.argv[1:])
