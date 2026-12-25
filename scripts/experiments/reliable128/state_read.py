"""Post-hoc paired read-back. Test the card, and whether asking varies with the selected earlier outcome."""
from . import *
from .edition import last_question
from .appendix import tab,render
from ..dk_joint42.state import raw,state
from collections import Counter,defaultdict
from itertools import combinations
import re

def fields(x):
    def part(prefix):
        lines=[t.removeprefix(prefix)for t in x.splitlines()if t.startswith(prefix)]
        assert len(lines)<=1
        return lines[0]if lines else ''
    return dict(fact=part('学情依据：'),bridge=part('两题联系：'),math=part('数学提示：'),ask=part('可用的下一问：'))

def mask_status(s):
    return re.sub(r'(?m)^(学情依据：\[\d+\] 当次)(正确|错误)(。)',r'\1〔记录〕\3',s)

def collect():
    d=R/'repair01'
    assert sha(d/'draft.jsonl')==read(d/'manifest.json')['draft']
    assert sha(raw/'sft_legacy.jsonl')==read(raw/'manifest.json')['files']['sft_legacy.jsonl']
    assert sha(raw/'manifest.json')=='4b7b40c22d66b22872e5d9be1bf168c4329cf480b29eb4c10f338b96d6178598'
    refs={x['sample_id']:x for x in rows(raw/'sft_legacy.jsonl')}
    assert len(refs)==420
    entries=[];byq=defaultdict(list)
    for a,b,c in zip(rows(FIT),rows(d/'draft.jsonl'),cases(),strict=True):
        st=state(a,refs[a['id']],b['i'],True)
        assert c['id']==a['id'] and b['i']==st['i']==c['i'] and st['q']==b['q']==c['q']
        assert st['strict']==c['strict'] and st['tied']==c['same'] and not st['visible_same']
        assert st['visible']==len(c['history'])
        g=fields(b['T3']);p=b['proof']
        assert g['math'] and g['ask'] and bool(g['bridge'])==bool(g['fact'])==bool(p)
        masked=mask_status(b['T3'])
        if p:
            assert g['fact'].startswith('['+p['old']+'] 当次'+p['result']+'。')
            assert p['record'] in c['history'] and p['record'].endswith(p['result'])
            assert masked!=b['T3']
        else:assert masked==b['T3']
        t=dict(**st,**g,prior=p['old'] if p else None,status=p['result']if p else None,
               strategy=c['strategy'],diagnosis=a['prediction'],masked=digest(masked),teacher=digest(b['T3']),
               public=digest(a['public']),question=last_question(b['R3']),evidence=[v['old'] for v in b['ce_proof']])
        entries.append(t);byq[t['q']].append(t)
    sizes=('fact','bridge','math','ask','teacher','masked','strategy','diagnosis','public','question')
    counts=[dict(q=q,n=len(v),students=[x['i']for x in v],**{k:len({x[k]for x in v})for k in sizes})for q,v in byq.items()]
    rep=[k for k in counts if k['n']>1]
    pairs=[]
    for q,v in byq.items():
        for a,b in combinations(v,2):
            if not a['prior'] or a['prior']!=b['prior'] or a['status']==b['status']:continue
            if a['status']=='正确':a,b=b,a
            pairs.append(dict(wrong=a['i'],correct=b['i'],q=q,old=a['prior'],**{k:a[k]==b[k]for k in sizes}))
    def paired(ls):
        return dict(n=len(ls),people=len({p[k]for p in ls for k in ('wrong','correct')}),q=len({p['q']for p in ls}),
                equal={key:sum(x[key]for x in ls) for key in sizes})
    v=dict(n=len(entries),q=len(counts),repeated=sum(r['n']for r in rep),repeated_q=len(rep),
           per_field={k:dict(unique_nonempty=len({r[k] for r in entries if r[k]}),different_q=sum(r[k]>1 for r in rep),
             different_people=sum(r['n']for r in rep if r[k]>1),blank=sum(not r[k] for r in entries))for k in sizes},
           valid=sum(x['status']=='正确'for x in entries),wrong=sum(x['status']=='错误'for x in entries),
           skip=sum(not x['prior']for x in entries),pairs=paired(pairs),same_strategy=paired([p for p in pairs if p['strategy']]),
           same_diagnosis_and_strategy=paired([p for p in pairs if p['strategy']and p['diagnosis']]),
           totals={k:sum(v[k]for v in entries)for k in ['visible','strict','tied','related','right','earlier_same','excluded','visible_same']},
           visible={str(k):v for k,v in Counter(x['visible']for x in entries).items()},
           same_q_people=[v['i']for v in entries if v['earlier_same']],raw=sha(raw/'sft_legacy.jsonl'),
           draft=sha(d/'draft.jsonl'),fit=sha(FIT),procedure=sha(R/'学情差异补查说明.md'),code=sha(Path(__file__)))
    assert v['n']==128 and v['q']==57 and v['totals']['visible']==309
    assert v['totals']['strict']==25329 and v['totals']['tied']==143
    return v,entries,counts,pairs

def describe(v,entries,counts,pairs):
    cov=v['per_field'];st=v['same_strategy'];allpairs=v['pairs'];tot=v['totals']
    def line(title,field):
        a=cov[field]
        return [title,128-a['blank'],a['unique_nonempty'],a['different_q'],a['different_people']]
    def yes(a):return '相同'if a else '不同'
    return ['# 备课里写对了历史，下一问会跟着变吗？',
       f"**这一版还没有随学情调整下一问。** 128 人做 57 道当前题，其中 {v['repeated_q']} 道由多人作答，合计 {v['repeated']} 人。按题逐一对照，数学提示在 {cov['math']['different_q']} 道题上因人而异，教师的下一问在 {cov['ask']['different_q']} 道题上因人而异。这里核查教师额外看到的文字，不涉及模型实际回复。",
       '## 先查公开卡片有没有算错',
       f"从归档训练历史逐人重算。128 张卡片均与实际输入一致。原始 {tot['strict']+tot['tied']:,} 条中，{tot['tied']} 条与当前题同刻。只用更早的作答，按知识点有交集找出 {tot['related']:,} 条，其中 {tot['right']:,} 条答对。再按最近、相似、正误等条件保留 {tot['visible']} 条可引用作答。同题型一对数的顺序为正确数、作答数。",
       f"相关统计中有 {len(v['same_q_people'])} 人遇到过相同题号，合计 {tot['earlier_same']} 次。公开引用清单中同一当前题号有 {tot['visible_same']} 条。过去做过同一题的次数与可引用次数必须分开。教师新备课引用了 {v['valid']} 人的一道正确旧题、{v['wrong']} 人的一道错误旧题，其余 {v['skip']} 人没有合适的联系。学生示范允许引用两题。",
       '## 同一道题，教师收到的哪一部分有区别',
       tab(['比较的文字','有内容的人数','全组不同写法','同题写法有差别的题数','涉及人数'],[
            line('公开输入全文','public'),line('教师新增的整份备课','teacher'),line('旧题与正误','fact'),
            line('两题联系或区别','bridge'),line('本题数学提示','math'),line('备课建议的下一问','ask'),
            line('示范正文最后一个问句','question')]),
       f"末问仅指最后一条带问号的句子。9 人使用直接布置任务的句式，没有问号，仍可有具体的一步。最后两列在 {v['repeated_q']} 道重复题、{v['repeated']} 人中数，有写与留空也算不同。不同写法只按原文，不能推断意义不同。每个人的公开卡及策略仍可影响实际生成。表中的教师新增备课不含公开卡。",
       '## 在旧题结果相反的人之间比较',
       f"找到 {allpairs['people']} 人、{allpairs['q']} 道题的 {allpairs['n']} 对记录。每对当前题相同，教师引用的旧题也相同。教学策略一致的 {st['n']} 对里，遮住“当次正确”或“当次错误”后，有 {st['equal']['masked']} 对教师备课全文完全一样。这里只遮住结果，不改其他标点和文字。学生可能重复出现在几对中。",
       tab(['答错旧题者','答对旧题者','当前题','引用旧题','预测诊断','策略','遮住结果后的备课','建议的下一问','示范末问文字'],
            [[p['wrong'],p['correct'],p['q'],p['old'],yes(p['diagnosis']),yes(p['strategy']),yes(p['masked']),yes(p['ask']),yes(p['question'])]for p in pairs]),
       '### 第 9 人与第 109 人',
       '两人都做过 2287 题，也都在解 2288 题。第 9 人旧题答错，第 109 人答对。两份额外备课给的提问相同。',
       '> '+entries[8]['ask'],
       '示范正文的末问却有区别。',
       '> 第 9 人　'+entries[8]['question']+'\n>\n> 第 109 人　'+entries[108]['question'],
       '下一步可以固定已查证的旧题事实和数学关系，只比较“所有人同一句提问”和“先让学生回忆或先让学生迁移”。旧题答错可以先问“你还记得被除数和商、余数有什么关系吗”，答对过则可以请学生直接把关系代入本题的和。两者都是教学尝试，不能由一次正误断定谁掌握了什么。',
       '以上是本轮候选冻结后的[补充观察](学情差异补查说明.md)，不追加模型调用或训练，不证实个性化提问的收益。实际材料及逐题核算见 [state01](state01/)。']

def verify(write=False):
    d=R/'state01'
    if write:d.mkdir(exist_ok=False)
    assert d.is_dir()
    v,a,c,p=collect()
    for k,w in [('people',a),('questions',c),('opposites',p)]:
        f=d/(k+'.jsonl')
        if write:lines(f,w)
        assert rows(f)==w
        v[k+'_sha']=sha(f)
    f=R/'学情与下一问.md'
    if not write:assert f.exists()
    v['article']=render(f,describe(v,a,c,p))
    if write:dump(d/'manifest.json',v)
    assert read(d/'manifest.json')==v
    return v

if __name__=='__main__':
    import sys
    assert __debug__ and sys.argv[1]in ('verify','write')
    v=verify(sys.argv[1]=='write')
    print(v['totals'],v['pairs'],v['same_strategy'])
