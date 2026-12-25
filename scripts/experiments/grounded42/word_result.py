"""Read the teacher's actual probability for each candidate on the same position."""
from pathlib import Path
import math, sys, re, html
from . import R,read,rows,dump,lines,sha,TEACHER
from . import word_pair as wp, word_batch, two_batch, returned_generations as returned

def readouts():
    wp.prepare()
    with word_batch.controls():
        for name in wp.NAMES:
            j=R/name
            two_batch.check(j)
            assert read(j/'equal_prefix.json')['anchors']==12
            proof=returned.one(j)
            assert proof['exit']==0 and proof['verification']==sha(j/'verified.json')
    s=read(j/'verified.json')
    assert s['gradients']==s['updates']==s['fit']==s['api']==s['dev']==0 and s['forward']==128
    assert s['parent']==TEACHER and s['first_replayed']
    out=[]
    drift=[]
    for u,t,v,w,old in zip(rows(wp.math_word.STAGE/'spans.jsonl'),rows(j/'payload/probe.jsonl'),
          rows(j/'result/measurements.jsonl'),rows(wp.OLD/'result/measurements.jsonl'),
          rows(R/'wordread01/rows.jsonl'),strict=True):
        assert u['i']==t['i']==v['i']==w['i']==old['i']==len(out)+1 and t['id']==v['id']==w['id']
        r={k:u[k] for k in ('i','q','image','depends','flag','position','reason')}
        if u['flag']!='N':
            r.update(correct=u['substitute'] if u['incorrect'] else u['original'],
                     wrong=u['original'] if u['incorrect'] else u['substitute'],
                     prior=u['prior'],following=u['following'],original=u['original'])
        for k in wp.GROUPS:
            now,before=v['conditions'][k],w['conditions'][k]
            assert now['prompt']==before['prompt']==wp.encode(t['prompts'][k])
            v0,v1=now['sample'],before['sample']
            assert v0['first']==v1['first'] and v0['last']==v1['last']
            delta=[abs(x-y) for x,y in zip(v0['lp'],v1['lp'],strict=True)]
            assert all(math.isfinite(x) for x in delta)
            drift.append(dict(i=u['i'],condition=k,positions=len(delta),changed=sum(x!=0 for x in delta),
                   mx=max(delta),token_logit_agrees=v0['token_logit']==v1['token_logit'],z_agrees=v0['log_z']==v1['log_z']))
            a=wp.read_pair(u,t,now)
            if u['flag']=='N':assert a is None
            else:
                prediction='wrong' if u['incorrect'] else 'correct'
                idx=u['position']-1
                assert old[k]['p']==math.exp(v1['lp'][idx]) and a[prediction]==math.exp(v0['lp'][idx])
                a['prior_replay_delta']=a[prediction]-old[k]['p']
                r[k]=a
        out.append(r)
    assert len(out)==128 and len(drift)==384
    return out,drift

def string(x):
    return str(x).replace('|','&#124;').replace('\r','').replace('\n',' ')

def percent(x):
    if 0<x<.0001:return '%.2g%%'%(100*x)
    return '%.2f%%'%(100*x)

def ci(x):
    return '%+.2f ［%+.2f，%+.2f］'%tuple(100*n for n in [x['mean'],*x['ci']])

def report(home,data,groups,check):
    h=['# 7B 自己写到这里，固定教师更支持哪一个词','',
       '同一名 7B 教师，分别看原备课、加数学、再加学情。只给它看模型已经写出的部分，取它对两个候选的下一个词概率。原始回复和候选只差一个词元。训练池固定 128 人、57 道题，93 人有比较位置。另 35 人没有合适的位置，原样回放两遍核对。没有训练和裁判调用。','',
       '## 先看实际例子','',
       '各格依次列出局部正确词、局部错误词的原始概率。二者不一定占满 100%。其他词的概率没有重新分配给这两个词。','',
       '|人序|已经写到|正确 / 错误|原备课|加数学|再加学情|','|---:|---|---|---:|---:|---:|']
    for i in (95,18,93,109,34):
        x=data[i-1]
        z=[' / '.join(percent(x[k][p]) for p in ('correct','wrong')) for k in wp.GROUPS]
        h+=['|'+str(i)+'|'+string(x['prior'][-19:])+'|'+string(x['correct']+' / '+x['wrong'])+'|'+'|'.join(z)+'|']
    h+=['','第 95 人谈两个奇数相加或相减。第 18 人比较五个加油时间。第 93 人已知相差 108，对应两份。第 109 人写出被除数的表达式。第 34 人要求长方形面积。','',
        '## 有多少处更支持正确词','',
        '下表依次给出正确词领先、两词同分、错误词领先的数量。教师可能更愿意换一种说法，两个词都没有被选中。正误依据是预先读过的完整局部数学陈述。需要读下文才能判断的，不用它来断定教师在当前位置已经能认出错误。','',
        '|范围|位置|题数|原备课|加数学|再加学情|','|---|---:|---:|---:|---:|---:|']
    subsets=[('CDEF','全部可比'),('CD','原句正确'),('EF','原句错误'),('CE','仅看前文即可判定'),('E','其中原句错误'),
             ('DF','判定需要下文'),('F','其中原句错误'),('CDEF_text','文字题'),('CDEF_image','含图题'),('EF_without32','原句错误，去掉第 32 人')]
    for key,label in subsets:
        g=groups[key]
        t=['、'.join(str(g['raw'][k][p]) for p in ('positive','tied','negative')) for k in wp.GROUPS]
        h+=['|'+label+'|'+str(g['n'])+'|'+str(g['q'])+'|'+'|'.join(t)+'|']
    h+=['','## 备课有没有把概率推向正确词','',
        '先用正确词的原始概率减去错误词的原始概率，再算增加备课内容前后的差。单位为百分点。正数表示两个候选的差距向正确词移动。按题号成组重抽 20,000 次，种子 42。翻转按错词领先转为对词领先、对词领先转为错词领先、任一条件两词相同的顺序列出。','',
        '|范围|位置|加数学的变化与 95% 区间|翻转和持平|再加学情的变化与 95% 区间|翻转和持平|','|---|---:|---|---|---|---|']
    for key,label in subsets:
        g=groups[key]
        t=[]
        for k in ['math-clean','state-math']:
            s=g['pairs'][k]
            t.extend([ci(s),'、'.join(str(s['flips'][w]) for w in ('repair','break','has_tie'))])
        h+=['|'+label+'|'+str(g['n'])+'|'+'|'.join(t)+'|']
    h+=['','## 核对范围','',
        '新旧回放共同的 %d 个原词预测中，%d 个对数概率有差异，最大绝对差 %.7g。两候选只在本次同卡同形状的前向内比较。前四人、三种备课的 12 对全词表 logits 均完全相同。'%(
            check['positions'],check['changed'],check['mx']),'',
        '这是见过原词概率之后的事后核对。每人至多一个位置，由同一位 AI 读者判定。第 32 人换了数字写法。没有新生成、参数更新、开发集样本或裁判请求。不能从两个候选谁排在前面推出学生下一次训练后必然改对。','',
        '[逐人概率](逐人双词.md) · [事前写下的口径](../同一前文的正误候选.md) · [原词核查](../wordread01/教师选的字.md) · [全部统计](verified.json)']
    (home/'教师选错词吗.md').write_text('\n'.join(h)+'\n','utf8')
    a=['# 固定 128 人逐一查看','',
        '按原序编号。每组均按正确词、错误词、其余全部词的次序。后文仅用于解释。','']
    for u in data:
        i=u['i']
        a+=['## 第 %d 人　题号 %s'%(i,u['q']),'']
        if u['flag']=='N':
            a+=['没有可比词。'+u['reason']+'。原文两遍前向相同。','']
            continue
        a+=['> '+html.escape(u['prior'].replace('\n',' '))+' **〔'+html.escape(u['original'])+'〕** '+html.escape(u['following'].replace('\n',' ')),'',
            u['reason']+'。'+('判断需要看下文。' if u['depends'] else '前文和候选已足够判断该局部关系。')+'第 %d 个词元。'%u['position'],'',
            '|条件|正确词 '+string(u['correct'])+'|错误词 '+string(u['wrong'])+'|其余|','|---|---:|---:|---:|']
        for k,lab in zip(wp.GROUPS,['原备课','加数学','再加学情']):
            a+=['|'+lab+'|'+'|'.join(percent(u[k][p]) for p in ('correct','wrong','other'))+'|']
        a+=['']
    (home/'逐人双词.md').write_text('\n'.join(a)+'\n','utf8')

def run(tag):
    assert re.fullmatch('wordpairread[0-9]{2}',tag)
    data,d=readouts()
    g=wp.summarize(data)
    c=dict(positions=sum(v['positions'] for v in d),changed=sum(v['changed'] for v in d),mx=max(v['mx'] for v in d),
        identical_logit=sum(v['token_logit_agrees'] for v in d),identical_z=sum(v['z_agrees'] for v in d))
    home=R/tag
    home.mkdir()
    lines(home/'rows.jsonl',data)
    lines(home/'replay.jsonl',d)
    report(home,data,g,c)
    dump(home/'verified.json',dict(forward=128,pairs=93,unmarked=35,training=0,updates=0,api=0,dev=0,
        locked=sha(wp.HERE/'locked.json'),program=sha(Path(__file__)),groups=g,replay=c,
        signatures={k:sha(R/k/'equal_prefix.json') for k in wp.NAMES},
        files={p.name:sha(p) for p in home.iterdir()}))
    print('checked',tag,c,g['EF']['pairs'])

if __name__=='__main__':run(*sys.argv[1:])
