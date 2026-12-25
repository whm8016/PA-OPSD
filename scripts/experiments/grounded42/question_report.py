"""Produce the two linked, per-student reading sheets from a verified comparison."""
from pathlib import Path
from collections import Counter
import re
import sys
from . import R,read,rows,sha,dump

def fmt(x):
    return ('%+.4f'%x).replace('-', '−')

def interval(x):
    return '%s ［%s, %s］'%(fmt(x['mean']),fmt(x['ci'][0]),fmt(x['ci'][1]))

def heading(s):
    return '|'+s+'|'

def table(v,k,name):
    z=v[k]
    return heading(f"{name}|{z['n']}|{z['questions']}|{interval(z['target']['change'])}|{interval(z['sample']['change'])}|{interval(z['target_minus_sample'])}")

def report(first,second):
    assert re.fullmatch('lastread[0-9]{2}',first) and re.fullmatch('lastcheck[0-9]{2}',second)
    f=R/first
    g=R/second
    a=read(f/'verified.json')
    check=read(g/'verified.json')
    assert check['source']==sha(f/'verified.json') and check['program']==sha(f/'independent.py')
    assert a['rows']==sha(f/'rows.jsonl') and check['labels']==a['labels']
    assert sha(f/'start.json')==a['source']
    for k,v in read(f/'start.json')['inputs'].items():
        assert sha(Path(k))==v
    z=rows(f/'rows.jsonl')
    bits=Counter((int(x['target']['instruction']['change']>0),int(x['sample']['question']['change']>0))
                 for x in z if x['sample']['question'])
    assert bits=={(1,1):28,(1,0):65,(0,1):10,(0,0):19}
    assert len(z)==128 and a['shorter']==0 and a['labels']==dict(A=40,B=73,U=9,N=6)
    q=a['by_group']
    assert q['main']['sample']['covered']==6 and q['main']['target']['covered']==449
    assert q['main']['sample']['positions']==2311 and q['main']['target']['positions']==2623
    assert a['end_token']==117 and q['main']['target']['change']['tie']==q['main']['sample']['change']['tie']==0
    brief=['# 老师有了备课以后，在哪一份稿子上能用好它','',
        '[128 对原句和判读理由](逐人问句.md) · [计算约定](../自写问句核查约定.md) · [当前方法](../现在的方法.md) · [开发集结果](../数学组结果.md)','',
        '固定同一位 7B 教师，分别让它接着两份稿子的前文往下写。一次按原备课，一次多给核准的数学关系和一句问法。只读取原词的概率。**有 65 人，教师更容易接出修订稿上的末问，却更难接出 7B 自己的那个问句。** 这两种问法可能都成立。概率变化只告诉我们原来那句话受到了怎样的影响。','',
        '## 第 109 人，为什么会有两条路','',
        '商为 49，余数为 19。被除数与除数之和为 2019，求被除数。若除数为 x，则 2019 = 49x + 19 + x。','',
        '7B 已经写出被除数为 x×49+19，接着让孩子写等式。示范稿先请孩子数份数。两者都在教同一道题，给孩子留下的那一步不同。','',
        '|训练序号|修订稿问句|原词变化|7B 自己写的问句|原词变化|','|---:|---|---:|---|---:|']
    details=['# 从 128 份修订稿和 7B 的自写稿中取出的问句','',
        '[返回汇总](两份问句.md)。点每行序号看完整训练原稿、历史和备课。正数表示加数学提示后更愿接着写原词，负数表示更不愿接着写。两条路各自使用原来的前文，表中变化按词元平均。横线表示没有问号，保留其等长结尾的读数。题目中含问号的占位符也可能被切开。','',
        '|序号|修订稿末问或指令|变化|7B 自写稿末个问号句|变化|自写稿等长结尾变化|只看问的步骤|理由|',
        '|---:|---|---:|---|---:|---:|---|---|']
    def entry(x,short):
        s=x['sample']['question']
        i=x['i']
        esc=lambda t:t.replace('|','&#124;').replace('[','&#91;').replace(']','&#93;')
        parts=[f'[{i}](../pair06/逐人对照.html#fit-{i})',esc(x['reviewed']),
            fmt(x['target']['instruction']['change']),esc(x['own']) if s else '—',fmt(s['change']) if s else '—']
        if not short:
            parts.extend([fmt(x['sample']['tail']['change']),
                {'A':'问同一步','B':'问不同步骤','U':'不清楚','N':'无问号'}[x['label']],x['note']])
        return heading('|'.join(parts))
    for i in [109,25,34]:
        brief.append(entry(z[i-1],True))
    details.extend(entry(x,False) for x in z)
    brief+=['','第 25 人，两份都问底角和，变化方向仍不同。第 34 人，两份都问如何列式求宽，变化同为正。把答案写得不像修订稿，不能直接算成数学错误。','',
        '## 谁在教哪一条路','',
        '- 示范稿由 7B 照着前面的字预测下一个字，采用交叉熵。教师在示范稿上的概率是在训练后另行复查的，没当成这条路的训练目标。',
        '- 在线蒸馏用的是 7B 实际自己写出的前文。教师多看备课，对整个词表给出概率。训练时算正向 KL，目标覆盖不止原词。只看原词降低，无法判断替代词更好还是更差。','',
        '## 先看人数，再看平均强度','',
        '同一批人，修订稿取审核过的末问或指令，7B 稿按最后一个问号机械取句。122 人有问号，覆盖 56 道题。无问号的 6 人只进全组比较。','',
        '|数学提示加入后|自写问句原词上升|自写问句原词下降|合计|','|---|---:|---:|---:|',
        '|修订稿末问原词上升|28|65|93|','|修订稿末问原词下降|10|19|29|','|合计|38|84|122|','',
        '取每个位置上新增备课后的原词自然对数概率减原先的数，先按稿内词元平均，再按人平均。最后一列先作同人差再汇总。95% 区间按题号配对重抽 20,000 次，种子 42。单位为每词元自然对数，不能换算成正确率。','',
        '|各取哪一段|人数|题数|修订稿|7B 自写稿|修订稿变化减自写稿变化|',
        '|---|---:|---:|---:|---:|---:|']
    for k,name in [('bodies','两份全文，去掉停止符'),('ends','末问与自写稿等长结尾'),('main','末问与自写稿问句'),('both','两份都按问号取句'),
       ('inner','同主比较，只收完全位于自写问句内的词元'),('both_inner','两份都按问号且只取句内完整词元'),
       ('AB','只取要求明确的问句'),('A','其中，问同一步'),('B','其中，问不同步骤'),('U','指代或要求不清'),('N_tail','没有问号，比较等长结尾')]:
        brief.append(table(q,k,name))
    brief+=['','首两行保留 128 人、57 道题。第二行把自写稿末段截到与修订稿末问一样长，共 2,741 个词元。117 人写出了停止符，11 人没有，末段可能是指令、鼓励或截断文字。所有 128 人都有足够长的末段。','',
        '按问号取句时，一名 AI 阅读者在查看新分数前判了步骤。40 人问同一步，73 人不同，9 人不清楚，6 人无问号。相同只说明希望学生做的那一步相近，有时也会依赖前一句。题目里的填空符和“发现了吗”都可能被提取。未按主观标签删除主比较中的任何一句。此处未复评数学正误。','',
        '## 哪些词在备课里就已出现','',
        '在 122 人里，若把当前位置连同前面三个词元凑成一串，要求它出现在新增后的教师输入中、没有在原输入中出现，修订稿末问有 449/2,623 个这样的位置，自写问句只有 6/2,311。原句重合提供了一种解释，数学关系与例句仍需分开检验。已见过部分原稿及早先的总分，这是事后分析。','',
        '**怎样再查。** 在同一个实际自写前文后，给出两种同样自然、只在关键关系有别的后续，分别测正确和错误续写的相对概率。最后看撤去备课后的自由回答。分开测这两步，才知道教师是要纠正错误、只偏好例句的措辞，还是教给了 7B 能独立使用的数学关系。当前结果没有回答这一点。','',
        '核查只读既有训练批，没有新训练、模型前向、裁判调用或接触封存集。原始证据见[按人保存的读数](rows.jsonl)、[全表与各组区间](verified.json)、[换一种分词边界和区间算法复核](../'+second+'/verified.json)、[训练入口核查](../审阅.md)。']
    h={}
    for path,t in [(f/'逐人问句.md',details),(f/'两份问句.md',brief)]:
        with path.open('x',encoding='utf8') as out:out.write('\n'.join(t)+'\n')
        h[path.name]=sha(path)
    dump(f/'report.json',dict(inputs=sha(f/'verified.json'),check=sha(g/'verified.json'),code=sha(Path(__file__)),outputs=h))
    print(h)

if __name__=='__main__':
    report(*sys.argv[1:])
