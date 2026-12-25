"""Check prior mathematical relations against both the question bank and the exact visible histories."""
from . import *
from .appendix import render,tab
from collections import Counter,defaultdict
from math import comb, factorial

from itertools import permutations,product
import re,sys

def outcome(o):
    return ','.join(re.sub(r'\s+', '',(o.get('options')or{}).get(m,m).replace('$','').replace(r'\times','×')) for m in o['answer'])

def defect(o):
    if o['type']!='单选':return ''
    opts=o.get('options')or {}
    if len(opts)<2 or any(re.search('选我|查看答案|点击|跳过|提交',s)for s in opts.values()):return '仅有查看答案选项'
    if len({s.strip() for s in opts.values()})<len(opts):return '不同选项对应同一内容'
    return ''

def recalc():
    # Constants, positions and diagrams transcribed from the training data. No student solution is assumed.
    numbers=[23487,3568,8875,6765,5880,7538,198954,6512,93625,864,407]
    pieces=sorted(int(''.join(x))for x in permutations('01479',4)if x[0]!='0'and sum(map(int,x))%3==0)
    assert all(int(a)%3==0 and len(str(a))==4 for a in pieces)
    honey=[k for k in range(1,12)if k<=12-k<=10]
    assert honey==[2,3,4,5,6]and (1,11) not in [(k,12-k)for k in honey]
    assert 13*27+27==378 and divmod(378,27)!=(13,27)
    assert 15*12==10*18 and divmod(137,6)==(22,5)
    small_rectangles=[(3,8),(12,2),(6,4)]
    shortest=min(range(3),key=lambda i:sum(small_rectangles[i]))
    assert all(a*b*4==12*8 for a,b in small_rectangles)
    x=(34-30)//(5-3)
    assert 37-(3*x+7)==(16-5*x)+18
    # Every elementary quantity below is scoped to the cited prior, never put into a live prompt.
    counts={
      66:comb(5,2)*comb(7,2),159:14*8//2,187:'不能'if sum([1]*5)%2!=30%2 else '能',
      216:4-1,411:comb(7,3)-comb(4,2)*comb(3,1),423:len(honey),442:4*(11+7),443:factorial(4),450:5*2,
      612:'A版%d本，B版%d本'%(50//2*3,50//2),686:400//(200//10+200//40),687:24//(12//6+8//4+4//2),
      718:','.join(str(sum(n%v==0 for n in numbers))for v in (2,4,8)),768:88-10,771:(100+8)//2,
      780:comb(5,2)*comb(4,2),1099:2*2,1102:2*6+3,1110:2*4,
      1118:(17-1)//4,1119:7+1,1121:(14+1)*30+14,1122:11*4+5,1124:9*4+8,
      1183:f'{10*10},{10*7}',1319:2*(20+12+14),1323:2*(10+8)+2*(2*10+8),
      1350:6*3//2,1366:12*6//9,1502:next(x for x in (3,4,5)if x%2==0),
      1682:sum(sum(n%k==0 for k in (2,3,5))%2==0 for n in range(1,2007)),
      1832:'不存在' if (264+57)%2 else '存在',1840:pieces[4],1929:20*11//2,
      1946:sum(x!='巧'and y!='巧'and x!=y for x,y in product('巧棒薯',repeat=2)),
      2177:sum(t*(5-i)for i,t in enumerate(sorted([8,10,13,15,20]))),
      2196:','.join([str(180//3)]*3),2269:sum(1 for k in range(1,8)if 7-k>0),
      2270:18//2-3,2274:4*(8+4),2275:'图'+'①②③'[shortest],
      2281:10*6//2,2283:48//4,2285:7*15+6,2286:5*9+4,2287:(137-5)//22,2290:24*18+13,
      2292:(16-1)//3,2388:2*(3*4+2*4),2412:6*10,2418:10*5,2422:9*20+8,2426:7*15+6,
      2577:sum(x!=0 and x!=2 for x in range(3)),2621:'一号山%d只，二号山%d只，三号山%d只．'%(32+4,32-4+8,32-8),
      2676:f'7,{7*48//8}',2736:f'{7-1},{7*19+6}',3251:(34-30)//(5-3),3640:320-(320-2)//3,
      3647:13*(27+1)+27,3813:94-(5-3)*10+(7-1),3814:47-(38-26),3815:201-((9-3)*10+6-8),
      3816:(3240-90)//9,3891:72//8,4124:(150*2)//(60-40)*(60+40),4135:comb(5,2),
      4144:180-2*30,4325:(48-36)//(4-2),4659:7-1,4936:f'{8+1},{(8+1)*20+8}',5322:2*(2*(40+6)-5)}
    return {str(k):str(v) for k,v in counts.items()}

def run():
    prev=read(OLD/'origin01/verified.json')
    bank=Path(prev['meta'])
    assert sha(bank)==prev['files']['questions.json']
    meta=read(bank)
    src=cases()
    dated=read(R/'option01/timing.json')
    assert not {37,74}&set(dated['before']) and sha(SRC/'release_options.tsv')==dated['edits']
    assert dated['plan']==sha(R/'旧题选项补查说明.md')
    ps=rows(R/'repair01/draft.jsonl')
    assert sha(R/'repair01/draft.jsonl')==read(R/'repair01/manifest.json')['draft']
    table={}
    for line in (SRC/'prior_topics.tsv').read_text('utf8').splitlines():
        k,topic,proof,key=line.split(' ')
        assert k not in table
        table[k]=dict(q=k,topic=topic,check=proof,answer=key)
    fig=read(R/'figures01/registry.json')
    ids={t['name']:t for t in fig}
    def refs(x):return sorted(set(re.findall(r'question_\d+-image_\d+',str(x))))
    def compare(x,q):
        m=meta[q]
        pics=refs([m['content'],m.get('options')])
        assert pics==refs(x)
        for p in pics:assert sha(ids[p]['file'])==ids[p]['sha']
        return pics
    math=recalc()
    quoted=defaultdict(list);cardq=defaultdict(list);oldstatus=Counter()
    weak=[];all_cards=[];present=set()
    for s,z in zip(src,ps,strict=True):
        assert s['i']==z['i']and s['q']==z['q']
        compare(s['header'],s['q'])
        assert not defect(meta[s['q']])
        present.add(s['q'])
        use={t['old']:t['record'] for t in z['ce_proof']}
        assert len(use)==len(z['ce_proof'])
        tprior=z['proof']['old']if z['proof']else None
        assert not tprior or tprior in use
        for item in s['history']:
            k=item.splitlines()[0].strip('[]')
            cardq[k].append(s['i'])
            pics=compare(item,k)
            tag=defect(meta[k])
            row=dict(i=s['i'],q=s['q'],prior=k,used=k in use,used_teacher=k==tprior,warning=tag,
                     visible_hash=digest(item),fig=pics,status=item.split('结果: ')[-1])
            if tag:weak.append(row)
            all_cards.append(row)
            if k in use:
                assert item==use[k]
                oldstatus[row['status']]+=1
                quoted[k].append(s['i'])
                entry=table[k]
                if tag:
                    assert entry['answer']=='只看题意'and z['i']in (37,74)
                else:
                    assert outcome(meta[k])==entry['answer'],(k,outcome(meta[k]),entry['answer'])
                    if k in math:assert math[k]==entry['answer'],(k,math[k],entry['answer'])
                entry.update(method='仅核准题意'if tag else '算式复算'if k in math else '核图或题面',
                             fig=pics,warning=tag,answer_source=outcome(meta[k]),official=digest(meta[k]),question=meta[k]['content'])
        assert set(use)<=set(e.splitlines()[0].strip('[]')for e in s['history'])
    assert set(quoted)==set(table) and set(math)<=set(table)
    for k,rec in table.items():rec['i']=quoted[k]
    assert len(all_cards)==309 and len(cardq)==206 and len(quoted)==81 and len(present)==57
    assert sum(map(len,quoted.values()))==123 and sum(z['used_teacher'] for z in all_cards)==118
    assert {r['i']for r in weak}=={37,43,46,74}
    assert {r['i']for r in weak if r['used']}=={37,74}
    report=dict(n=128,visible=len(all_cards),distinct=len(cardq),citations=sum(map(len,quoted.values())),distinct_used=len(table),
          overlap=sorted(present&set(table),key=int),figs=sum(bool(t['fig'])for t in table.values()),
          methods=dict(Counter(t['method']for t in table.values())),warnings=weak,all_status=dict(oldstatus),
          proof=sha(SRC/'prior_topics.tsv'),script=sha(Path(__file__)),focus=sha(R/'option01/timing.json'),
          input=sha(R/'repair01/draft.jsonl'),meta=sha(bank),scope='selected prior questions, no student process labels')
    return report,all_cards,list(table.values())

def body(r,q):
    m=r['methods']
    return ['# 旧题数学条件与记录能证明什么',
       f"128 人公开卡共 {r['visible']} 条作答，涉及 {r['distinct']} 道不同的旧题。新示范挑了 {r['citations']} 条作答，去重后 {r['distinct_used']} 道。教师的 118 次引用均在这批题内。每人只能使用自己卡里的题和结果，不能套用另一位学生的经历。下表是核对人员可查的材料，答案不进新训练文本。",
       f"核对了 {r['figs']} 道含图旧题。{m['算式复算']} 题按手工抄录的条件或图中数值复算，{m['核图或题面']} 题通过原图或题面核查，{m['仅核准题意']} 题只能确认题意。检查数学关系和题库答案并不能还原学生当时的解法、速度或错误原因。题库对补图题给出的数字也不能证明补图过程。",
       '## 对“正确”记录再作限制',
       tab(['人','旧题','卡片记录','核对发现','被修订材料引用'],[[x['i'],x['prior'],x['status'],x['warning'],'仅比较题意'if x['used']else'否']for x in r['warnings']]),
       '449 的三个选项在题库、卡片中都引用同一个图像名。3087 和 574 只有“选我即可查看答案”。这些题的正误标签不能可靠反映实际完成情况。引用过它们的第 37、74 人只保留可用的题意与数学联系。另看第 94 人，3647 题末的 378 虽然算术正确，却使用了不合法的余数。修订备课已把这个条件讲清。',
       '## 逐题核对表',
       tab(['旧题号','对应人员','题意与所求','核对的条件或推导','核对结果','方式'],
          [[t['q'],'、'.join(map(str,t['i'])),t['topic'],t['check'],t['answer'],t['method']]for t in q]),
       '题意文字来自 XES3G5M 归档，用法依据 LongTutor 固定训练样本。详见[原图索引](figures01/原图索引.html)、[作答与旧题对应表](option01/visible.jsonl)、[原文和复算摘要](option01/questions.jsonl)、[补查顺序及限制](旧题选项补查说明.md)。']

def verify(write=False):
    v,a,q=run()
    d=R/'option01'
    for name,items in (('visible',a),('questions',q)):
        p=d/(name+'.jsonl')
        if write:freeze(d,p.name,items)
        assert rows(p)==items
        v[name+'_hash']=sha(p)
    text=R/'旧题数学与证据.md'
    if not write:assert text.exists()
    v['document']=render(text,body(v,q))
    if write:freeze(d,'manifest.json',v)
    assert read(d/'manifest.json')==v
    return v
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('check','write','verify')
    info=run()[0]if sys.argv[1]=='check'else verify(sys.argv[1]=='write')
    print(info['n'],info['methods'],len(info['warnings']),info['all_status'])
