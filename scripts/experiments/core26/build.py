"""Freeze controlled differences on the same 128 ordered responses; no inference or API."""
from . import *
from collections import Counter
import sys,copy,re
from ..grounded42.targets import guides

AUDIT=R/'audit02'
HEAD='\n同一学习者同一题的旧稿复核，仅供备课。不要假定现在仍然出错，不复述批注。'
COMMON='核对题目给出的关系和量，再用学情卡检查历史正误。让学生自己完成一步。'
def natural(i,s):
    # Retain the mathematical subject after replacing an internal reference.
    s=re.sub(r'（(?:如)?\[\d+\]）|（题号\d+）','',s)
    if i in {5,16,23,29,31,36,41,46,55,79,87,93,104,113,121,123}:
        s=re.sub(r'\[\d+\]','',s)
    elif i==103:s=s.replace('[187]题','选数求和的题')
    else:s=re.sub(r'\[\d+\]','那道题',s)
    for a,b in [('做对过数长方形的，','做对过数长方形的题，'),('类似的那道题','类似的数回题'),
                ('那道题那道','那道'),('做对过那道题里','做对过'),('答对过那道题里','答对过'),
                ('之前做那道题差倍问题答对了','之前做对过一道差倍问题'),
                ('那道题看书页数那道题','看书页数那道题'),('做对了那道题里137','做对了137'),
                ('你之前在那道题遇到的是','你之前遇到过'),('做对过那道题，那道题要','做对过一道题，要'),
                ('你做对过那道题，那时两个袋子相同','你做对过装牛奶的题，那时两个袋子相同'),
                ('你做对的那道题也有括号','你做对的那道方程题也有括号'),
                ('那道题里有余数','以前那道除法题里有余数'),('那道题里给了商和余数','以前那道除法题里给了商和余数'),
                ('做对过那道题“底角','做对过“底角'),('做过那道题“底角','做过“底角'),
                ('你做对过那道题，那里','你做对过一道路线题，那里')]:
        s=s.replace(a,b)
    # Never seed the worked example with the actual two unknown operands.
    if i==121:s=s.replace('12和120','23和230')
    if i==29:s=s.replace('再顺着8、9往下看，从这一列转到下一列之前，每列放了几个数？','看看8和9分别排在哪个方向，再找每列有几个数，好吗？')
    if i==49:s=s.replace('右边括号前有减号，','如果右边的符号也是x，括号前有减号，')
    if i==37:s=s.replace('求顶角的题（如）','求顶角的题')
    assert not re.search(r'第\s*\d+\s*题|题号|\[\d+\]|<\||image_',s)
    return s

def prepared(x,i,guide):
    # Keep the original stock plan and its evidence whitelist; avoid using a second, unverified demo.
    t=copy.deepcopy(x['teacher']);s=x['public'][1]['content']
    assert t[0]==x['public'][0] and t[1]['content'].startswith(s)
    old=t[1]['content'][len(s):];start,rem=old.split('教学示范中可参考的片段（仅供备课）\n')
    ex,end=rem.split('请按给定学情和指定策略写给学生。')
    assert ex.strip() and '数学切入点' in start
    ids={k[1:k.index(']')] for k in card(x)['可引用历史'] if k.endswith('正确')}
    assert set(re.findall(r'\[(\d+)\]',end))==ids,(i,end,ids)
    if qid(x)=='756':start=start.replace('每分钟','每秒')
    if qid(x)=='1530':guide='请先观察图中有没有数字0，如果有，把它四周不能画线的边打叉，再检查圈出的两点。'
    if qid(x)=='1516':guide='请先看7、8和9各在哪里，从7数到72一共数了多少个数？'
    if qid(x)=='3252':guide='先核对几个符号是否相同。若右边的符号用x表示，52减去括号里的x减40要怎样去括号？'
    if qid(x)=='2284':guide='请在图中找出垂直标记，用它判断给出的长度中哪些是配对的底和高。'
    if qid(x)=='1531':guide='先找第3行和第3列的提示数，再核对目标格和树的位置。'
    end=end.replace('从中选与本题最相关的一题，准确说出两题共同的数学关系','确有联系时才回顾旧题，用题意说明共同点')
    t[1]['content']=s+start+'可参考的引导问题（只供备课）\n'+guide+'\n请按给定学情和指定策略写给学生。'+end+'题号仅供内部定位，给孩子说题意，不显示编号。'
    return t

def vars_for(c):
    if c is None:return dict.fromkeys('ABCDEF','')
    f=c['pre']+c['first']+c['rest']
    return dict(A='',B=HEAD+'\n'+COMMON,C=HEAD+'\n'+c['reason'],D=HEAD+'\n'+c['fact'],
                E=HEAD+'\n'+c['reason']+'\n'+c['fact'],F=HEAD+'\n修订稿供参考\n'+f)

def build(tag):
    assert __debug__ and re.fullmatch('data[0-9]{2}',tag)
    dest=R/tag;dest.mkdir()
    z=read(AUDIT/'verified.json')
    assert sha(S/'audit.py')==z['source_code'] and all(sha(AUDIT/k)==v for k,v in z['files'].items())
    xs=rows(DK/'fit.jsonl');rv=rows(REV/'targets/review.jsonl');guid=guides();audit=rows(AUDIT/'audit.jsonl')
    dev=rows(DK/'dev.jsonl')
    fit=[];book=[];records=[]
    for i,(x,v,g) in enumerate(zip(xs,audit,rv,strict=True)):
        assert x['id']==v['id']==g['id']==z['fit'][i] and x['id'] not in z['dev']
        route=v['demo_route']
        s=v['raw_demo'] if route=='D' else g['content']
        demo=natural(i,s)
        t=prepared(x,i,guid[qid(x)][2])
        fix=v['correction']
        options=vars_for(fix)
        common=dict(i=i,id=x['id'],q=qid(x),public=x['public'],prediction=x['prediction'],teacher=t)
        if fix:
            p=fix['prefix']; good=encode(fix['first']);bad=encode(fix['negative'])
            assert engine().decode(p+good,skip_special_tokens=False)==fix['pre']+fix['first']
            assert good!=bad and min(len(good),len(bad))>0 and EOS not in good+bad
            corr=dict(gold=p+good,keep=[0]*len(p)+[1]*len(good))
            probe=dict(pre=p,good=good,bad=bad)
        else:
            corr=None;probe=dict(pre=[],good=encode(demo)+[EOS],bad=None)
        target=encode(demo)+[EOS]
        assert len(target)<=320 and EOS not in target[:-1]
        kind=v['first_decision']
        fit.append(dict(**common,full=target,corr=corr,kind=kind,extra=options['E']))
        book.append(dict(**common,kind=kind,variants=options,**probe))
        records.append(dict(i=i,id=x['id'],q=qid(x),origin='original_DK' if route=='D' else 'cached_'+v['revision'],
            changed=s!=demo,text=demo,full_tokens=len(target),first_tokens=len(good) if fix else 0,first=fix['first'] if fix else '',
            excerpt=t[1]['content'][len(x['public'][1]['content']):],variant=options['E']))
    lines(dest/'fit.jsonl',fit);lines(dest/'dev.jsonl',dev)
    lines(dest/'p0.jsonl',book);lines(dest/'ledger.jsonl',records)
    summary=dict(n=len(fit),dev=len(dev),audit=sha(AUDIT/'verified.json'),script=sha(__file__),
        sources=dict(Counter(e['origin'] for e in records)),natural=sum(x['changed'] for x in records),
        counts=dict(Counter(x['kind'] for x in fit)),demo=sum(x['full_tokens'] for x in records),
        first=sum(x['first_tokens'] for x in records),fallback=sum(x['full_tokens'] for x in records if not x['first_tokens']),
        files={p.name:sha(p) for p in dest.iterdir()},api=0)
    dump(dest/'verified.json',summary);print(summary)
if __name__=='__main__':build(sys.argv[1])
