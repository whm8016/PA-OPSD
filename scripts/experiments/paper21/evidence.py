"""Offline provenance and blinded math packets. Never edit a prediction."""
from . import P, PRIOR, R, DK, read, rows, dump, lines, sha, hidden, fit_job
from ..tutor_loss20.history_review import scan, OFFICIAL, PINS, DEV
from ..dk_teacher128 import header,qid,card
import hashlib,sys,random,json,html,math
from collections import defaultdict

def job(k):
    return PRIOR/'b1_fit01' if k=='b1' else fit_job(k)

def source(k,dev,full):
    d=job(k)
    path=d/'result/responses.jsonl'
    assert sha(path)==read(d/'verified.json')['sha']==read(d/'returned.json')['files']['result/responses.jsonl']
    assert sha(d/'payload/dev.jsonl')==PINS[DEV]
    raw=rows(path)
    return [scan(x,y,u) for x,y,u in zip(dev,raw,full,strict=True)]

def public_example(x,key):
    # An internal record pointer is bound to one learner and time. No free text is passed through.
    visible=card(x)['可引用历史']
    current=header(x)
    when=current.split('时间: ')[1].splitlines()[0]
    matched=[h for h in visible if h.splitlines()[0]=='['+key+']' and h.split('时间: ')[1].splitlines()[0]<when]
    if len(matched)!=1 or qid(x)==key:return None
    z=matched[0]
    body=z.split('知识点:')[0].strip().splitlines()[1:]
    if any('image_' in v for v in body):return None
    return dict(stem=' '.join(body).replace('$$',''),record=z.split('结果: ')[-1].strip())

def base_detail(dest,dev,data):
    ex=rows(PRIOR/'phrasesfinal01/b1.jsonl')
    assert rows(PRIOR/'blindfinal01/b1.jsonl')==rows(dest/'b1.jsonl')
    for orig,fresh in zip(rows(PRIOR/'historyfinal01/b1.jsonl'),data,strict=True):
        assert all(orig['flags'][k]==v for k,v in fresh['flags'].items())
    assert len(data)==140 and len(ex)==140
    keys=['has_ref','outside','never','says_right_on_wrong','praise_wrong','first_right','truncated']
    combined=[]
    for i,(x,z,tag) in enumerate(zip(dev,data,ex,strict=True)):
        assert tag['i']==i+1 and tag['qid']==z['qid']
        assert tag['text_only']==('image_' not in header(x))
        assert tag['text_only']==(tag['main'] is not None)
        combined.append(dict(i=i+1,question=header(x),response=z['text'],visible=card(x)['可引用历史'],flags=z['flags'],math=tag))
    groups={'全部':combined,'纯文字题':[x for x in combined if x['math']['text_only']]}
    for code in ('E','P','D','U'):
        groups[code]=[x for x in combined if x['math']['main']==code]
    stats={k:dict(n=len(g),**{key:sum(int(x['flags'][key]) for x in g) for key in keys}) for k,g in groups.items()}
    assert stats['E']['n']==38 and stats['E']['outside']==4 and stats['E']['first_right']==24
    lines(dest/'paired.jsonl',combined)
    sample=combined[22]
    v=public_example(dev[22],'3812')
    assert v and v['record']=='错误' and '少30' in v['stem'] and '3812' in sample['response'] and '做对' in sample['response']
    example='你以前做过一道把加数十位上的数字看错的题。这一次，变的是被减数，减数没变。先想想，差从 90 变成 3240，增加了多少？被减数末尾多写一个 0，变成原来的 10 倍，那多出来的是原来的几倍？'
    dump(dest/'example.json',dict(source=v,manual=example))
    out=['# 题号真实，仍然可能讲错','',
    '用等权正向 KL 组的 140 份原始首答核查。第三列指引用了学生可见卡以外的旧题号，第四列要求在该学生全部 199 条历史里也查不到。最后一列与其他列可以重叠。','',
    '|范围|人数|引用卡外旧题|完整历史未见|明说错题做对|首引卡内答对题|',
    '|---|---:|---:|---:|---:|---:|']
    for k,name in [('全部','全部'),('纯文字题','纯文字题'),('E','其中数学有明确错误'),('P','其中可正确推进一步')]:
        t=stats[k]
        out.append(f"|{name}|{t['n']}|{t['outside']}|{t['never']}|{t['says_right_on_wrong']}|{t['first_right']}|")
    out+=['','数学为既有 AI 逐稿核查。错题说对只统计能据编号定位的明确说法，不包含不带编号的虚构经历。54 份含图片占位，不能用 38/140 估计数学错误率。这些数不能推断因果。','',
      '## 第 23 位学生','', '旧题记录为「'+v['stem']+'」，当时结果为错误。原稿如下。','',
      '> '+sample['response'].replace('\n','\n> '),'','### 面向学生的示例','',example,'',
      '这段为手写示例。现有评价没有自动替换题号这一步，官方评分保留原稿。本例按学生、严格时间和卡内来源核对题面。缺失、多义、缺图无法查证时，跳过引用并从当前题发问。核验一道旧题的存在、核验学生是否做对、核验导师能否讲清本题要分开做。','',
      '[逐人核查数据](paired.jsonl) · [原始回复及提示词元](../../tutor_loss20_20261220_r1/b1_fit01/result/responses.jsonl)']
    (dest/'题号与数学错误.md').write_text('\n'.join(out)+'\n','utf8')
    return stats

def pack(tag,arms):
    d=R/tag;d.mkdir()
    assert sha(DEV)==PINS[DEV] and sha(OFFICIAL)==PINS[OFFICIAL]
    dev,full=rows(DEV),rows(OFFICIAL)
    assert len(dev)==len(full)==140
    by={};stats={};detail={}
    for k in arms:
        z=source(k,dev,full);by[k]=z;lines(d/(k+'.jsonl'),z)
        if k=='b1':detail=base_detail(d,dev,z)
        stats[k]={key:sum(x['flags'][key] for x in z) for key in z[0]['flags']}
    # Key by exact learner and original raw reply only. No labels sent to reviewers.
    records=defaultdict(list)
    for i,x in enumerate(dev):
        if 'image_' not in header(x):
            for k in arms:records[(i,by[k][i]['text'])].append(k)
    ls=list(records);random.Random(91220).shuffle(ls)
    mapping=[];blind=[]
    for j,(i,t) in enumerate(ls):
        stem=header(dev[i]).split('知识点:')[0].splitlines()[2:]
        blind.append(dict(n=j+1,question=' '.join(stem).replace('$$',''),reply=t))
        mapping.append(dict(n=j+1,i=i,arms=records[(i,t)]))
    assert sum(len(a['arms']) for a in mapping)==len(arms)*86
    lines(d/'key.jsonl',mapping);lines(d/'blind.jsonl',blind)
    dump(d/'verified.json',dict(arms=arms,stats=stats,detail=detail,n=140,blind=len(blind),api=0,
         sources={k:sha(job(k)/'result/responses.jsonl') for k in arms},files={x.name:sha(x) for x in d.iterdir()}))
    print('OK',tag,len(blind),list(stats))
if __name__=='__main__':
    hidden();pack(sys.argv[1],sys.argv[2:])
