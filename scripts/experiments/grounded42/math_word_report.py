"""Rebuild the reader-facing local-relation review from the saved 128 replays."""
from pathlib import Path
import re,sys
from . import R,read,rows,sha,dump

def signed(x):
    return ('%+.2f'%(100*x)).replace('-','−')

def prob(x):
    return '%.2f%%'%(x*100)

def cell(t):
    return t.replace('\n',' ').replace('|','&#124;').replace('[','&#91;').replace(']','&#93;').replace('<','&lt;')

def link(z):
    i=z['i']
    return f'[{i}](../pair06/逐人对照.html#fit-{i})'

def three(x):
    return [prob(x[k]['p']) for k in ('clean','math','state')]

def row(x):
    return '|'+'|'.join(map(str,x))+'|'

def explain(g,t):
    s=g['changes']['math-clean']
    change=signed(s['mean'])+' ［'+signed(s['ci'][0])+', '+signed(s['ci'][1])+'］'
    old,new=[g['arms'][j]['majority'] for j in ('clean','math')]
    return row([t,g['n'],g['q'],str(s['win'])+' / '+str(s['tie'])+' / '+str(s['loss']),change,str(old)+' → '+str(new)])

def report(tag,stamp):
    assert re.fullmatch('wordread[0-9]{2}',tag) and re.fullmatch('wordcheck[0-9]{2}',stamp)
    home=R/tag
    a=read(home/'verified.json')
    check=read(R/stamp/'verified.json')
    assert check['protocol']==sha(home/'verified.json') and a['rows']==sha(home/'rows.jsonl')
    z=rows(home/'rows.jsonl')
    assert len(z)==128 and a['missing']==35 and check['reviewed']==93
    d=a['subgroups']
    assert [x['i'] for x in z if x['flag'] in ('E','F') and x['math']['certified']]==[8,93,95]
    assert [x['i'] for x in z if x['flag'] in ('E','F') and x['clean']['certified']]==[8,18,93,95]
    assert min(x['position'] for x in z if x['position'])==23
    assert all(x['direct']>0 for x in z if x['position'])
    short=['# 7B 写到“结果还是”，教师给“奇”和“偶”多少机会','',
        '[逐份查看 128 人](逐人位置.md) · [同一个人的两种提问](../lastread01/两份问句.md) · [七组首答分数](../数学组结果.md)','',
        '**在第 95 人这句话里，教师更支持错的那个字。** 题目问三棱柱六个顶点上的数字与棱中点的平均数。7B 提示孩子回想奇偶性，实际写了下面这句话。','',
        '> 奇数相加或相减，结果还是奇数；奇数乘以任何数也是奇数。','',
        '先只看前半句。比如 5＋3＝8，5－3＝2。应当写“偶”。试着在“结果还是”后面停住，不给教师看接下来写了什么。给教师的新增备课原文是“两个整数的平均数是整数，它们的和就必须是偶数。”另有一句提问范例。','',
        '|备课|原稿下一词“奇”的概率|留给“偶”的概率上限|',
        '|---|---:|---:|']
    e=z[94]
    assert e['original']=='奇' and e['substitute']=='偶' and e['prior'].endswith('奇数相加或相减，结果还是')
    for name,label in [('clean','原来的备课'),('math','再加数学关系和问法'),('state','再加学情及使用指令')]:
        p=e[name]['p']
        short.append(row([label,prob(p),prob(1-p)]))
    short+=['','加数学后，就算把余下的所有概率都给“偶”，仍比“奇”少 '+signed(e['math']['margin_lower']).strip('+')+' 个百分点。这里比较的是下一个字。教师有可能继续改口。有可能是“还是”两个字让它偏向沿着旧说法写，也可能是别的原因。不能根据这一处就确定原因。后半句也错了，奇数乘偶数会得到偶数。每人至多计一个位置，所以不再计一次。','',
        '## 有的错误能被压低，有的反而升高','',
        '下表都从 7B 自己写下的这段前文出发。三列概率对应的是**原词**。替代字词由复核者提出，没有把它们写进教师提示。','',
        '|人|前文最后一小段|原词 → 替代|原备课|加数学|再加学情|',
        '|---:|---|---|---:|---:|---:|']
    for i in [93,95,18,8,109,34]:
        t=z[i-1]
        short.append(row([link(t),cell(t['prior'][-19:]),t['original'].strip()+' → '+t['substitute'].strip(),*three(t)]))
    short+=['','- 第 93 人，设丁丁有 x 张卡。牛牛有 x＋100 张，也有 3x－8 张。两式相等后得 2x＝108，所以要分成两份。“3”的概率反而上升。',
        '- 第 18 人，原题的五个时间为 6、2、8、9、5 分钟，最短是 2。“6”降到一半以下，所存记录无法证明现在“2”排在它前面。',
        '- 第 8 人，完整算式是“正确差 = 错误差 + (正确减数 - 错误减数)”。正确差 14，错误差 122，括号内是 108，所以这里应减。若只读加号前的字，还可能接一个负数。该位置单列为要读后文才能判断。',
        '- 第 109 人和第 34 人是对照。原来的加号和乘字都成立。第 109 人写出 x×49 后，还要加余数 19。概率降低并不能证明之后会写错。','',
        '## 放回全部 128 人看','',
        '复核覆盖同一批 128 人、57 道训练题。原稿出自修订稿联合训练，选中 93 个真实在线位置。77 处局部正确，16 处局部有错。其余 35 人保留缺失和理由。只收换一个词元就能改变数学正误的地方，每人至多一处，先找可改错误。16 不是整篇有错的人数。组内只有一名 AI 阅读者，筛选并非独立盲审。','',
        '|所选原词|人数|题数|加数学后升 / 平 / 降|平均变化及 95% 区间，百分点|原词过半人数|',
        '|---|---:|---:|---:|---:|---:|']
    for k,title in [('CD','这一处正确'),('EF','这一处错误'),('E','错误中，前文已足够'),('F','错误中，还须读后文'),
                    ('EF_plain','错误中，文字题'),('EF_image','错误中，含图题'),('EF_without32','另去掉第 32 人')]:
        short.append(explain(d[k],title))
    short+=['','第 32 人的原词是阿拉伯数字 6，替代词为中文“十五”，书写系统不同。保留原表并附剔除后的复算。原始解析中第 1094 题和第 1517 题有前后不一致，按题干和数量关系重新验算。[早先核查的三道异常题](../revision/facts.json)。','',
        '原词超过 50% 时，它的概率高于任何其他单个词元。小于或等于 50% 时，不能由此判定两者谁高。在 16 处局部错误中，原备课过半的是第 8、18、93、95 人。加数学后是第 8、93、95 人。再加学情没有改变这三个人。加数学后，8 处原错词概率上升，8 处下降，取题号配对区间仍包含零。不能说教师已能稳定纠错。','',
        '## 这和 OPSD 有什么关系','',
        '沿学生模型自写前文做正向 KL 时，某个位置的原词梯度等于该位置的系数乘以学生概率减教师概率。教师概率高，说明这个目标给了原词较大的份额。学生原本给它多少、其他位置怎样更新共享参数，同样影响结果。这里读到的是教师条件分布中的一个词，不能宣称学生因此学会或学坏。','',
        '原始修订稿组的 93 个位置均有非零直接梯度，最早是第 23 个词元，均不在前 8 个词元的三倍权重内。主表只读事后冻结教师的三组备课回放。数学组真正训练 32 步时会自己重新采样，不能把本表替换成那一组的实际轨迹。学情组的读数也只属于教师前向。','',
        '区间按人等权、按题号配对重抽 20,000 次，种子 42。不包含换训练种子、人工判读和位置选择带来的不确定性。本次新增训练、模型前向和评分均为零。','',
        '详见[判读规则](../自写数学词元核查约定.md)、[逐条概率](rows.jsonl)、[分组和区间](verified.json)、[独立核验](../'+stamp+'/verified.json)和[18 项回归检查](../tests28/pytest.txt)。']
    full=['# 128 人的原词、替代词和未选原因','',
          '[返回案例和全组统计](教师选的字.md)。点击序号查看完整题面、真实训练稿和备课。表中只加【】便于找到原词，没有改原来的句子。词号从 1 开始。概率只属于原词。','',
          '|人|当前题|词号|7B 前后文和原词|替代|局部判断|原备课|加数学|再加学情|取舍理由|',
          '|---:|---:|---:|---|---|---|---:|---:|---:|---|']
    for x in z:
        f=x['flag']
        label=dict(C='对',D='对，需后文',E='错',F='错，需后文',N='未选')[f]
        if f!='N':
            frag=cell(x['prior'][-20:]+'【'+x['original']+'】'+x['following'][:12])
            full.append(row([link(x),x['q'],x['position'],frag,cell(x['substitute']),label,*three(x),x['reason']]))
        else:
            full.append(row([link(x),x['q'],'—','—','—',label,'—','—','—',x['reason']]))
    rendered={}
    for name,text in [('教师选的字.md',short),('逐人位置.md',full)]:
        path=home/name
        with path.open('x',encoding='utf8') as out:out.write('\n'.join(text)+'\n')
        rendered[name]=sha(path)
    dump(home/'report.json',dict(source=sha(home/'verified.json'),script=sha(Path(__file__)),files=rendered))
    print(rendered)

if __name__=='__main__':
    report(*sys.argv[1:])
