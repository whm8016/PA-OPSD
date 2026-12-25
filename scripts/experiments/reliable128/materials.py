"""Recompute what an exact replay of the proposed material would contain.
This is a local readback, not a rollout or a GKD update.
"""
from . import *
from .guard import validate,events,arithmetic,result
from .edition import retention,last_question,rebuild
from .state_read import fields,mask_status
from .appendix import render,tab
from .anchors import normalize
from ..tutor_harness20.design import tokenizer
from collections import Counter,defaultdict
from itertools import combinations
from statistics import mean
import re,sys

D=R/'package_check01'
SHEET=R/'交付长度与提问补查说明.md'
LABELS={'R0':'首版旧示范','R1':'上次整篇改写','R2':'仅按约束写稿','R3':'匿名复读前候选','R':'补查后拟用稿'}

def length_read(body):
    enc=tokenizer().encode(body,add_special_tokens=False)
    assert ids(body)==enc.ids and tokenizer().decode(enc.ids,skip_special_tokens=False)==body
    last=max(body.rfind('？'),body.rfind('?'))
    pos=None
    if last>=0:
        pos=max(i+1 for i,(start,end) in enumerate(enc.offsets) if start<=last<end)
        assert tokenizer().decode(enc.ids[:pos],skip_special_tokens=False).count(body[last])==body.count(body[last])
    limits={}
    for n in [192,512]:
        prefix=tokenizer().decode(enc.ids[:n],skip_special_tokens=False)
        lost=pos is not None and pos>n
        limits[str(n)]=dict(body_over=len(enc.ids)>n,eos_over=len(enc.ids)+1>n,lost_question=lost)
        if pos is not None:assert lost==(prefix.count(body[last])<body.count(body[last]))
    return dict(n=len(enc.ids),pos=pos,last=last_question(body),limits=limits)

def take():
    for folder,key,name in [('repair01','draft','draft.jsonl'),('blind1','texts','texts.jsonl'),
            ('state01','people_sha','people.jsonl'),('blind3','changes','changes.jsonl'),('blind4','changes','changes.jsonl')]:
        assert sha(R/folder/name)==read(R/folder/'manifest.json')[key]
    extras=[v for tag in ('blind3','blind4') for v in rows(R/tag/'changes.jsonl')]
    changed={v['i']:v for v in extras}
    assert len(changed)==len(extras)==17
    known={t['i']:t['original']['text'] for t in rows(OLD/'trace01/positions.jsonl')}
    assert len(known)==17
    records=[]
    for src,first,d,b,card in zip(cases(),rows(R/'blind1/texts.jsonl'),rows(R/'repair01/draft.jsonl'),
                 rows(FIT),rows(R/'state01/people.jsonl'),strict=True):
        i=src['i'];assert i==d['i']==first['i']==card['i'] and card['q']==src['q']
        assert src['id']==b['id'] and src['public_sha']==digest(b['public'])
        v=changed.get(i,d)
        r=v['R3'];t=v['T3'];h=events(src);p=d['proof']
        if i in changed:
            assert rebuild(d['R3'],v['ce_diff'])==r and rebuild(d['T3'],v['teacher_diff'])==t
        if i not in (37,74):
            check=validate(src,dict(d,R3=r,T3=t))
            status=p['result'] if p else None
        else:
            assert p['record']==h[p['old']] and result(h[p['old']])=='正确'
            assert '不评价当时的表现' in t and not re.search(r'当次正|答对|做对|选对|答错',r+t)
            status='只比题意'
            check=dict(history=[digest(p['record'])],verified_math=arithmetic(src,dict(d,R3=r,T3=t)))
        if i in known:
            phrase=normalize(known[i])[0]
            assert phrase in normalize(src['R0'])[0] and phrase not in normalize(r)[0] and phrase not in normalize(t)[0]
        assert all(not re.search(r'(?<!\d)'+code+r'(?!\d)',r)for code in [*h,d['q']])
        f=fields(t)
        assert f['math']==card['math'] and f['ask']==card['ask']
        assert f['bridge']==card['bridge'] and f['ask'] and f['math']
        assert (f['fact']!=card['fact'])==(d['T3']!=t)
        if p:
            assert p['old']in h and p['old']==card['prior'] and f['fact'].startswith('['+p['old']+']')
        sizes={k:length_read(v0)for k,v0 in dict(R0=first['R0'],R1=first['R1'],R2=first['R2'],R3=d['R3'],R=r).items()}
        method='unchanged' if r==src['R0'] else 'replace' if d['method']=='replace' else 'partial'
        records.append(dict(i=i,q=d['q'],status=status,old=card['prior'],method=method,source=src['source'],
           strategy=src['strategy'],prediction=b['prediction'],references=card['evidence'],
           ce=digest(r),teacher=digest(t),teacher_len=len(ids(t)),masked=digest(mask_status(t)),
           ce_changed=d['R3']!=r,note_changed=d['T3']!=t,original17=i in known,proof=check['history'],
           sizes=sizes,retention=retention(src['R0'],r),**f,question=sizes['R']['last'],public=card['public']))
    return records

def stats(rows0):
    total=len(rows0)
    assert total==128 and sum(x['ce_changed']for x in rows0)==17 and sum(x['note_changed']for x in rows0)==10
    assert sum(x['original17']for x in rows0)==17
    unchanged=[x['i']for x in rows0 if x['method']=='unchanged']
    status=dict(Counter(x['status']or'未引用'for x in rows0))
    assert status=={'正确':95,'错误':21,'只比题意':2,'未引用':10}
    cost={}
    for k in LABELS:
        a=[r['sizes'][k]for r in rows0]
        one=dict(n=len(a),mean=round(mean(x['n']for x in a),2),max=max(x['n']for x in a),
                 with_question=sum(x['pos']is not None for x in a))
        for n in ('192','512'):
            one[n]={col:[r['i']for r in rows0 if r['sizes'][k]['limits'][n][col]]for col in ['body_over','eos_over','lost_question']}
        cost[k]=one
    group=defaultdict(list)
    for row in rows0:group[row['q']].append(row)
    repeated={q:g for q,g in group.items()if len(g)>1}
    metrics=['public','fact','bridge','math','ask','question','teacher','masked']
    dif={}
    for k in metrics:
        hit=[g for g in repeated.values()if len({row[k]for row in g})>1]
        dif[k]=dict(different_q=len(hit),different_people=sum(map(len,hit)),
                 unique_nonempty=len({v[k]for v in rows0 if v[k]}),blank=sum(not v[k]for v in rows0))
    pairs=[]
    for q,g in group.items():
        for x,y in combinations(g,2):
            if not x['old'] or x['old']!=y['old'] or {x['status'],y['status']}!={'正确','错误'}:continue
            a,b=(x,y)if x['status']=='错误'else(y,x)
            pairs.append(dict(q=q,wrong=a['i'],correct=b['i'],old=a['old'],
               **{k:x[k]==y[k]for k in metrics+['strategy','prediction']}))
    same=[p for p in pairs if p['strategy']and p['prediction']]
    assert len(group)==57 and len(repeated)==30 and sum(map(len,repeated.values()))==101
    assert dif['math']['different_q']==dif['ask']['different_q']==0
    res=[t['retention']for t in rows0]
    return dict(n=total,status=status,by_version=cost,style=dict(Counter(t['method'] for t in rows0)),unchanged=unchanged,
            over_old=sum(t['sizes']['R']['n']>=t['sizes']['R0']['n'] for t in rows0),
            preserved=round(100*sum(t['keep']for t in res)/sum(t['length_old']for t in res),2),
            sentences=sum(t['same_sentences']for t in res),old_sentences=sum(t['total_sentences']for t in res),
            last=dict(Counter(x['question']for x in res)),per_field=dif,
            avg_note=round(mean(x['teacher_len']for x in rows0),2),pairs=len(pairs),
            same_strategy=dict(n=len(same),equal={k:sum(t[k]for t in same)for k in metrics}),
            pair_count=len({p[k]for p in pairs for k in ('correct','wrong')}),modified=[x['i']for x in rows0 if x['ce_changed']]),pairs

def article(s,pairs):
    d=s['by_version'];f=s['per_field'];a=s['same_strategy'];b=d['R'];old=d['R0']
    def row(k,n):
        g=d[k];t=g[n]
        return [LABELS[k],g['mean'],g['max'],len(t['body_over']),len(t['eos_over']),g['with_question'],len(t['lost_question'])]
    body=['# 修订后保留了多少原话，最后一问能写完吗',
        '对照两次补查后的拟用文本和匿名复读前的候选。这里做本地分词和证据对齐，不判断生成模型的实际截断率。只有总表及交付清单完成复核后才能按文件使用。',
        f"拟用的 128 份示范中，{s['style']['partial']} 份局部修订，{s['style']['replace']} 份改换正文，{s['style']['unchanged']} 份全文相同。去掉空白和格式符后，保留原文字符 {s['preserved']}%，{s['sentences']} / {s['old_sentences']} 个原句在文中仍可找到，{s['last'].get('same',0)} 人保留了最后一个问句。{s['over_old']} 人的示范在修订后没有变短。",
        '## 如果逐字复述，在给定预算下能否写完',
        '每行都是相同的 128 人。正文按实际 Qwen 分词器计算，先分完整段，再找最后一个中文或英文问号覆盖的词元。正文和连同结束符所需的长度分开报告。无问号不等于没有明确指令。末问未写完仅指最后一个问号超过预算。']
    for n in ('192','512'):
        body+=['### '+n+' 个生成词元',tab(['材料','平均正文','最长正文','正文超限','含结束符超限','有问号','末问未写完'],[row(k,n)for k in LABELS])]
    body +=[f"在 192 词元时，旧示范末问未写完的有 {len(old['192']['lost_question'])} 人，拟用示范有 {len(b['192']['lost_question'])} 人。拟用稿对应编号为 "+('、'.join(map(str,b['192']['lost_question']))or'无')+'。CE 使用完整示范。生成预算约束的是学生自写序列。示范长度和生成时的回复长度不能等同。',
            '## 拟用备课的学情有没有改变下一问',
            '旧题记录分为答对 95、答错 21、只引用题意 2、不引用 10。涉及 30 道多人作答的当前题，共 101 人。补查只改变了具体旧题的指代或能否据正误评价，没有改动备课的数学提示、两题联系和下一问。',
            tab(['字段','有内容的人','不同文本数','同题有差别的题数','涉及人数'],
            [[label,128-f[k]['blank'],f[k]['unique_nonempty'],f[k]['different_q'],f[k]['different_people']]for k,label in
             [('public','全部公开输入'),('fact','备课中的旧题和正误'),('bridge','两题联系'),('math','数学提示'),('ask','教师建议下一问'),('question','示范最后一问')]]),
            f"同一道当前题、同一道引用旧题、旧题正误相反，共 {s['pairs']} 对，涉及 {s['pair_count']} 人，配对有重复。同策略同诊断有 {a['n']} 对，遮住正误后有 {a['equal']['masked']} 对备课全文一样。对比[冻结稿](学情与下一问.md)，第 14 人补上了被减数的具体数位，和第 106 人的备课文字因此有别，下一问依然相同。不能据此推断模型最终答复一样。",
            tab(['当前题','引用旧题','答错者','答对者','同策略','隐藏正误后备课相同','教师建议下一问相同'],
              [[v['q'],v['old'],v['wrong'],v['correct'],*['是'if v[k]else'否'for k in ['strategy','masked','ask']]]for v in pairs]),
            '[补查说明](交付长度与提问补查说明.md) · [逐人分词及散列](package_check01/inputs.jsonl) · [机器统计](package_check01/summary.json)']
    return render(R/'交付长度与提问.md',body)

def run(write=False):
    rows0=take();s,pairs=stats(rows0)
    if write:D.mkdir()
    assert D.is_dir()
    m=dict(plan=sha(SHEET),code=sha(Path(__file__)),pre=sha(R/'repair01/draft.jsonl'),api=0,training=0)
    for filename,data in [('inputs.jsonl',rows0),('summary.json',s),('pairs.jsonl',pairs)]:
        if write:freeze(D,filename,data)
        assert data==(rows if filename.endswith('.jsonl')else read)(D/filename)
        m[filename]=sha(D/filename)
    m['article']=article(s,pairs)
    if write:freeze(D,'manifest.json',m)
    assert read(D/'manifest.json')==m
    return s

def compare(items,released,meta):
    checked=rows(D/'inputs.jsonl')
    s=read(D/'summary.json');m=read(D/'manifest.json')
    assert sha(D/'inputs.jsonl')==m['inputs.jsonl'] and sha(D/'summary.json')==m['summary.json']
    for z,v,w in zip(items,released,checked,strict=True):
        assert v['i']==w['i']and v['ce']==digest(z['content'])==w['ce']
        assert v['note']==digest(section(z))==w['teacher']
        assert v['ce_tokens']==w['sizes']['R']['n'] and v['note_tokens']==w['teacher_len']
        assert digest(z['public'])==w['public']
    assert meta['additional']==s['modified'] and meta['avg_ce']==s['by_version']['R']['mean']
    assert meta['avg_note']==s['avg_note'] and meta['over192']==len(s['by_version']['R']['192']['body_over'])
    return s

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('freeze','verify')
    s=run(sys.argv[1]=='freeze')
    print(s['style'],s['preserved'],s['same_strategy'],len(s['by_version']['R']['192']['lost_question']))
