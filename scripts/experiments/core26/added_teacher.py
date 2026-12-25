"""Secondary comparisons under fixed direct text. Reuse only completed, verified first replies."""
from . import *
from .neighbors import checked
from .tables import cell,row,tab,save,sign,fmt
from .stats import paired
from .rating import TEXT
from ..main24.baseline import METRICS
from statistics import mean
import sys
RULE=R/'保留OPSD对照约定.md'
SOURCE=R/'ratings01'
GRADED=R/'score01'
CONTRASTS=('b2-b1','b4-b3','b5-b1','b6-b3','b5-b2','b6-b4','b6-b2')
DIFF=(('b4-b3','b2-b1'),('b6-b3','b5-b1'),('b6-b4','b5-b2'))
ARMS2=tuple('b'+str(i) for i in range(1,7))
FIELDS=('M','step','D','coverage','strict_step','cautious_step_link','wrong_facts','grounded','B','cites','tokens')
SCORES=('mean4',*METRICS,'overall_score')

def trainings():
    doc=read(R/'full_check01/verified.json')
    bundles={}
    for k in ARMS2:
        d=R/doc['runs'][k];v=read(d/'verified.json');f=d/'result/rollouts.jsonl'
        assert doc['artifacts'][k]==sha(d/'verified.json') and v['artifacts'][f.name]==sha(f)
        assert v['steps']==32 and v['fit']==128 and v['teacher_unchanged']
        bundles[k]=rows(f)
    flags=[]
    for j,t in enumerate(zip(*(bundles[k] for k in ARMS2),strict=True)):
        f=dict(zip(ARMS2,t))
        assert all(r['i']==j and r['id']==t[0]['id'] and r['prompt']==t[0]['prompt'] for r in t)
        for a,b,c in [('b1','b2','b5'),('b3','b4','b6')]:
            assert all(f[a][v]==f[b][v]==f[c][v] for v in ['gold','keep'])
            assert f[a]['ce_weight']==1 and f[a]['kl_weight']==0
            assert all(f[x]['ce_weight']==f[x]['kl_weight']==.5 for x in (b,c))
            assert not any(f[x]['extra'] for x in (a,b))
        same=all(f['b1'][v]==f['b3'][v] for v in ['gold','keep'])
        assert f['b2']['teacher']==f['b4']['teacher'] and f['b5']['teacher']==f['b6']['teacher']
        assert (f['b4']['teacher']==f['b6']['teacher'])==same==(not f['b6']['extra'])==(not f['b5']['extra'])
        flags.append(dict(row=j+1,same_ce=same,extra=not same,full=sum(f['b1']['keep']),local_or_full=sum(f['b3']['keep'])))
    assert len(flags)==128 and sum(not q['same_ce'] for q in flags)==29
    return flags

def contrast(by,field,k,right=None):
    a,b=k.split('-')
    pool=[v for v in by if field not in TEXT or not v['image']]
    def side(arm):
        return [r['v'][arm][field] for r in pool]
    def difference(pair):
        c,d=pair.split('-')
        return [x-y for x,y in zip(side(c),side(d),strict=True)]
    x,y=(side(a),side(b)) if right is None else (difference(k),difference(right))
    return paired([z['q'] for z in pool],x,y)

def scope(values,scope):
    return [z for z in values if scope=='all' or z['strict']]

def offline(tag):
    d=R/tag;d.mkdir()
    flags=trainings()
    dev,_,_,x=checked()
    v=read(SOURCE/'verified.json')
    assert sha(SOURCE/'summary.json')==v['summary']
    main=read(SOURCE/'summary.json')
    values=[]
    for i,item in enumerate(dev,1):
        z=x[i,'b1']
        item=dict(i=i,id=item['id'],q=qid(item),image=z['image'],strict=z['strict'],v={})
        for k in ARMS2:
            t=x[i,k]
            assert all(item[n]==t[n] for n in ['i','id','q','image','strict'])
            item['v'][k]={f:t['tokens'] if f=='tokens' else t['local'][f] for f in FIELDS}
        values.append(item)
    stats={}
    for s in ['all','strict']:
        sub=scope(values,s)
        effects={k:{j:contrast(sub,j,k) for j in FIELDS} for k in CONTRASTS}
        interactions={a+'__'+b:{j:contrast(sub,j,a,b) for j in FIELDS} for a,b in DIFF}
        for k,w in effects.items():
            assert w['M']['n']==(86 if s=='all' else 47) and w['wrong_facts']['n']==(140 if s=='all' else 72)
            for field in set(w)&set(main[s]['pairs'].get(k,{})):
                assert main[s]['pairs'][k][field]==w[field]
        for field,v in main[s]['interaction'].items(): assert v==interactions['b6-b4__b5-b2'][field]
        stats[s]=dict(effects=effects,interactions=interactions)
    lines(d/'training.jsonl',flags);lines(d/'paired.jsonl',values);dump(d/'summary.json',stats)
    dump(d/'verified.json',dict(api=0,training=128,development=140,groups=6,rule=sha(RULE),
       ratings=sha(SOURCE/'verified.json'),full=sha(R/'full_check01/verified.json'),program=sha(__file__),
       files={f.name:sha(f) for f in d.iterdir()}))
    print('checked 6 training outputs and 140-person comparisons')
def title(key):return key.upper().replace('__','）减（').replace('-','−')

def finish(previous,tag):
    src=R/previous
    inp=read(src/'verified.json')
    assert sha(RULE)==inp['rule'] and sha(__file__)==inp['program']
    assert all(sha(src/k)==v for k,v in inp['files'].items())
    assert inp['ratings']==sha(SOURCE/'verified.json') and inp['full']==sha(R/'full_check01/verified.json')
    v=read(GRADED/'verified.json')
    assert v['requested_complete'] and all(sha(GRADED/n)==s for n,s in v['files'].items())
    assert sha(GRADED/'verified.json')==read(R/'recap01/verified.json')['records']==read(R/'account01/verified.json')['scoring']
    d=R/tag;d.mkdir()
    base=read(GRADED/'contrasts.json');stats=read(src/'summary.json')
    values=rows(src/'paired.jsonl')
    for k in ('b3','b4','b6'):
        for person,j in zip(values,rows(GRADED/(k+'.jsonl')),strict=True):
            assert all(person[n]==j[n] for n in ['id','q','strict'])
            assert j['mean4']==mean(j['scores'][f] for f in METRICS)
            person['v'][k].update(mean4=j['mean4'],**j['scores'])
    t=['# 直接学的文字相同，加入同源教师有哪些变化','',
       '这是看到本地判读后的补充比较。只用归档记录。[事后约定](../保留OPSD对照约定.md) · [全部八组原表](../tables01/全部结果表.md) · [训练核对](../'+previous+'/training.jsonl)','',
       '训练 128 人，六组均 32 步。已逐词核对 B1、B2、B5 三组直接目标和遮罩相同，B3、B4、B6 也相同。两套直接目标相差 29 人。B2 与 B4 的教师提示相同，B5 与 B6 的教师提示也相同。教师追加反馈的也是那 29 人。不同模型在更新后可生成不同的训练草稿。','',
       'B1、B3 只学直接目标。B2、B4 加普通备课的在线正向 KL。B5、B6 加带旧反馈的在线正向 KL。加入 KL 时，原 CE 权重由 1 调为 0.5，不能把效果解释为单独增加一段文字或单独打开一项损失。末行另列原定主比较。','',
       '所有数值按左减右，括号为按当前题整组重抽两万次的 95% 区间，种子 42。除平均词元数和教学分外均为百分点。各表同一学生配对，区间不含训练随机性。']
    for s in ['all','strict']:
        m=scope(values,s)
        block=stats[s]
        scores={k:{field:contrast(m,field,k) for field in SCORES} for k in ('b4-b3','b6-b3','b6-b4')}
        for k in ('b6-b3','b6-b4'):assert scores[k]==base[s][k]
        block['grades']=scores
        t+=['','## '+('全体 140 人，文字题 86 人' if s=='all' else '严格子集 72 人，文字题 47 人'),'',
            '文字题中的“同时可信”要求引导有效、没有说错经历或无据能力断言。“还能联系”在此基础上要求讲清可信的旧题关系。']
        for header,cols in [('比较 数学错 有效引导 代答 可判 同时可信 还能联系',FIELDS[:6]),('比较 历史失实 可信联系 无据能力断言 方括号旧号 平均词元数',FIELDS[6:])]:
            tab(t,header)
            for k,q in block['effects'].items():t.append(row(title(k),*[cell(q[f],f!='tokens') for f in cols]))
            t+=['','下一表连图题一起算。'] if '数学' in header else ['']
        t+=['教学分仅在两边都评满的组间比较。四项是历史、策略、连贯和易懂。总体是裁判另给的分数。']
        tab(t,'比较 四项均分 历史 策略 连贯 易懂 总体')
        for k,q in scores.items():t.append(row(title(k),*[cell(q[f],False) for f in SCORES]))
        t+=['','差的差用同一批人计算。第一行是普通备课下加入蒸馏时，两类监督目标各自发生的变化相减。第二行换成带反馈的备课，第三行固定 KL 开启、只看追加反馈。历史列含图题。']
        tab(t,'比较 数学错 有效引导 历史失实 可信联系')
        for k,q in block['interactions'].items():
            t.append(row('（'+title(k)+'）',*[cell(q[f]) for f in ['M','step','wrong_facts','grounded']]))
    t+=['','教学分不包含单列的数学正确性，不能以分数变化替代实错核对。B1、B5 未追加评分。无法从这些对比排除文风、长度、直接目标结束符与采样差异的影响。未扩充实验，未接触封存集。']
    save(d,'加入OPSD.md',t)
    dump(d/'summary.json',stats)
    dump(d/'verified.json',dict(api=0,prior=sha(src/'verified.json'),program=sha(__file__),grade=sha(GRADED/'verified.json'),
         files={f.name:sha(f) for f in d.iterdir()}))
    print('no new calls, all post-hoc contrasts complete')
if __name__=='__main__':{'offline':offline,'finish':finish}[sys.argv[1]](*sys.argv[2:])
