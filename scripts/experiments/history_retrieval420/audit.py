"""Public-only shadow retrieval. One slot per method, no change to the task card."""
import re, sys, json
from collections import Counter
from functools import lru_cache
import numpy as np
from ..clean420 import read, source, lines, rows, dump, sha, PIN
from ..study_cards.trajectory import make_card
from .embed import BASE, fields, public, eligible, stem, H, run
from pathlib import Path

BROAD = set('应用题 图形认知 图形的认识 认识平面图形 认识多边形 直线型 运算求解 综合与实践 测量 面积 几何图形 空间与图形 四边形 计数 整数 加减法应用 数与运算 除法'.split())
ALIAS = {'多边形的内角和':'多边形内角和', '平行四边形的面积公式':'平行四边形面积公式'}
RULES = {
    '多边形内角和':r'(?:[三四五六七八九十百\d多]+边形|三角形)的?内角和',
    '平行四边形面积':r'平行四边形.{0,24}面积|面积.{0,24}平行四边形',
    '三角形三边关系':r'三角形.{0,10}(?:三边|[两二]条边|第三边)|(?:两条边|三边).{0,10}三角形',
    '带余除法':r'余数|除以.{0,12}余|带余除法',
    '盈亏问题':r'(?:每.{0,10}(?:发|放|分).{0,10}){1}.{0,12}(?:多了|多出|还剩|还差|还缺|就少|正好分完)',
    '和倍问题':r'一共.{0,28}倍|倍.{0,28}一共',
    '一元一次方程候选':r'\\blacksquare.{0,32}=.{0,32}\\blacksquare',
}


@lru_cache(None)
def desc(s, tags):
    norm = set(ALIAS.get(w,w) for w in tags)
    detail = {w for w in norm if not w.endswith('模块') and w not in BROAD}
    cues = {k for k,v in RULES.items() if re.search(v,s)}
    masked = re.sub(r'\d+', '#',s)
    return norm,detail,cues,set(zip(masked,masked[1:]))


def iou(a,b):
    return len(a&b)/max(1,len(a|b))


def select(now, history, card, vectors):
    f=fields(now)
    tags=set(f['concepts'])
    s=stem(now)
    n,d,r,w=desc(s,f['concepts'])
    skip={fields(t)['qid'] for t in card}|{f['qid']}
    pool=[]
    for pos,t,p,gap in eligible(now,history):
        if p['qid'] in skip: continue
        u=stem(t)
        nn,dd,rr,ww=desc(u,p['concepts'])
        shared=tags & set(p['concepts'])
        lex=iou(w,ww)
        tag=iou(tags,set(p['concepts']))
        cosine=round(float(vectors[s]@vectors[u]),6)
        rel=r & rr
        specific=d & dd
        hybrid=iou(n,nn)+lex+cosine+0.75*bool(rel)
        pool.append(dict(pos=pos,text=t,qid=p['qid'],gap=gap,shared=sorted(shared),
                         specific=sorted(specific),relation=sorted(rel),
                         tag=tag,lex=lex,bge=cosine,hybrid=hybrid,
                         gate=bool(specific or rel)))
    matched=[a for a in pool if a['shared']]
    cautious=[a for a in pool if a['gate']]
    def pick(candidates,score):
        return max(candidates,key=lambda a:(score(a),-a['gap'],-a['pos']),default=None)
    choices={k:pick(matched,fun) for k,fun in {
        'recent':lambda a:0,'tag':lambda a:a['tag'],
        'word':lambda a:a['lex'],'combined':lambda a:a['tag']+a['lex'],
        'bge_tag_pool':lambda a:a['bge']}.items()}
    choices.update(word_all=pick(pool,lambda a:a['lex']),bge_all=pick(pool,lambda a:a['bge']),
                   hybrid_all=pick(pool,lambda a:a['hybrid']),
                   gated=pick(cautious,lambda a:a['hybrid']))
    return choices, len(pool),len(cautious)


def metrics(out):
    # Only after committing all selections. Do not feed these labels to select().
    counts=Counter()
    audit=[]
    for case,r in zip(rows(out/'candidates.jsonl'),source(),strict=True):
        assert case['id']==r['id']
        refs=set(re.findall(r'\[(\d+)\]',r['content']))-{fields(case['current'])['qid']}
        shown={fields(t)['qid'] for t in case['original']}
        missed=refs-shown
        available=missed & set(case['eligible_qids'])
        counts.update(dict(rows=1,uses_refs=bool(refs),outside=bool(missed),eligible=bool(available),
                           same_only=bool(missed-available),empty=not shown,strict=len(case['eligible_qids'])))
        hits=[]
        for name,a in case['alternatives'].items():
            hit=bool(a and a['qid'] in available)
            if hit: hits.append(name)
            counts[name+'_offered']+=bool(a)
            counts[name+'_hit']+=hit
            counts[name+'_resolved']+=bool(hit and len(missed)==1)
            counts[name+'_empty_to_2201']+=bool(not shown and a and a['qid']=='2201')
            counts[name+'_empty_filled']+=bool(not shown and a)
            counts[name+'_no_shared']+=bool(a and not a['shared'])
        audit.append(dict(i=case['i'],id=r['id'],content=r['content'],refs=sorted(refs),outside=sorted(missed),
                          eligible=sorted(available),hits=hits))
    assert (counts['rows'],counts['outside'],counts['eligible'],counts['same_only'],counts['empty'])==(420,187,90,100,17)
    lines(out/'posthoc.jsonl',audit)
    dump(out/'counts.json',counts)
    return counts


def audit(out):
    ed=BASE/sys.argv[2]
    assert ed.parent==BASE and read(ed/'config.json')['history']==sha(H)
    meta=read(ed/'status.json')
    assert sha(ed/'vectors.npy')==meta['sha'] and sha(ed/'stems.jsonl')==meta['stems']
    vectors=dict(zip(rows(ed/'stems.jsonl'),np.load(ed/'vectors.npy'),strict=True))
    dump(out/'config.json',dict(embedding=ed.name,script=sha(Path(__file__)),src=PIN,history=sha(H),
         policy='shadow use only, original fixed + <=1 candidate, strict earlier, abstain when gated out'))
    cases=list(public())
    lines(out/'manifest.jsonl',[dict(i=i,id=k) for i,k,*_ in cases])
    results=[]
    for i,k,q,h,old in cases:
        card=make_card(q,h)
        assert [h[j-1] for j in dict.fromkeys(x['pos'] for x in card['evidence'].values())]==old
        choices,total,gated=select(q,h,old,vectors)
        for x in choices.values():
            if x:
                assert x['text']==h[x['pos']-1] and x['gap']>0
                assert fields(x['text'])['date']<fields(q)['date']
                assert x['qid'] not in [fields(t)['qid'] for t in [q,*old]]
        if i in [29,327,367,391,413]:
            print(i,{name:a and a['qid'] for name,a in choices.items()},flush=True)
        if i==367: assert all(not a or a['qid']!='420' for a in choices.values())
        if i==391: assert choices['gated']['qid']=='2201' and choices['gated']['gap']==594
        results.append(dict(i=i,id=k,current=q,original=old,extra=choices['gated'],alternatives=choices,
                            eligible_qids=[p['qid'] for _,_,p,_ in eligible(q,h)],
                            total=total,gated=gated,ties=card['ties']))
    lines(out/'candidates.jsonl',results)
    sig=sha(out/'candidates.jsonl')
    counts=metrics(out)
    assert sha(out/'candidates.jsonl')==sig
    return dict(rows=counts['rows'],candidates_sha=sig,counts_sha=sha(out/'counts.json'),judge_calls=0,training=0)


if __name__=='__main__':
    run(audit)
