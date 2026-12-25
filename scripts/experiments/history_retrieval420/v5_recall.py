"""Cross-tag suggestions for V4. Deliberately separate from the card and diagnosis."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re

from .aligned_live import validate
from .embed import fields, stem
from .live import cc


# These are signatures of stated mathematical tasks, not claims about student actions.
# Very broad terms ("面积", "测量", "图形") are intentionally not sufficient.
@lru_cache(maxsize=8192)
def _signature(s):
    if re.search(r"(?:如图|下图|图中|图示|看图|阴影)", s):
        return ""
    if re.search(r"(?:[三四五六七八九十百千\d多nN]+边形|三角形)的?内角(?:度数)?(?:之)?和", s) and not re.search(r"外角|相差|比.*[多少]|剪|截|挖|拼", s):
        return "多边形内角和"
    if all(k in s for k in ("等腰三角形", "底角", "顶角")):
        return "等腰三角形顶角与底角"
    # A second equality may be a worked answer accidentally appended to the stem.
    if re.search(r"\\div|÷",s) and re.search(r"\\cdots|\\ldots|…|余",s) and s.count("=")==1:
        return "带余除法算式"
    if re.search(r"两数相除|除以",s) and "商" in s and "被除数" in s and re.search(r"被除数.{0,3}除数(?:两数)?的?和",s):
        return "给商及被除数与除数之和求未知数"
    if re.search("解方程|求出下面符号代表的值",s) and "=" in s:
        expr=re.sub(r"\\(?:black)?square|\\bullet|☆|□|[xX]", "X", s.split("，")[0])
        expr=expr.replace(r"\times","*")
        if "X" in expr and not re.search(r"\^|X\*?X|[/÷]X|\\(?:div|frac)|[yY]",expr):
            return "单未知数等式"
    if "每" in s and re.search("分给|每人|每个",s) and re.search("多出|余下|剩下|还剩",s) and re.search("差|缺|不够|少",s):
        return "两次分配一盈一亏"
    return ""


def _terms(s):
    u=re.sub(r"\d+","#",s)
    return set(zip(u,u[1:]))


def _eligible(current, history):
    # The sequence comes from the trusted official prefix. Validation rejects future
    # records, out-of-order events and extra fields in event text. A tie is allowed.
    now=fields(current)
    ids=set(now['concepts'])
    latest={}
    blocked={now['qid']}
    for pos,text in enumerate(history,1):
        item=fields(text)
        if ids.intersection(item['concepts']):
            blocked.add(item['qid'])
        latest[item['qid']]=(pos,text)
    for q,(pos,text) in latest.items():
        if q not in blocked:
            yield q,pos,text


def cross_candidates(now, history):
    """Accept V4 question_info and ordered public history_info. Return zero or one extra.

    A result is an internal suggestion only. Keep V4 positions intact and read the
    actual event with history[pos-1]. Never promote based on the lexical score alone.
    """
    checked=validate(dict(question_info=now,history_info=history))
    history=checked["history_info"]
    a=stem(now)
    role=_signature(a)
    if not role or "image_" in now:
        return []
    left=_terms(a)
    matches=[]
    for q,pos,t in _eligible(now,history):
        if "image_" in t:
            continue
        b=stem(t)
        if role!=_signature(b) or a==b:
            continue
        right=_terms(b)
        lex=len(left&right)/max(1,len(left|right))
        # Distinct mathematical clues are required even for lexically similar text.
        matches.append(dict(q=q,pos=pos,reason=role,lex=round(lex,6)))
    return sorted(matches,key=lambda z:(z['lex'],z['pos']),reverse=True)[:1]


def _read(p):
    return json.loads(p.read_text(encoding="utf8"))


def _rows(p):
    with p.open(encoding="utf8") as f:
        return list(map(json.loads,f))


def _write(p,v):
    with p.open("x",encoding="utf8") as f:
        json.dump(v,f,ensure_ascii=False,indent=2)


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _test():
    def event(q,s,t=3,tag='空间',result='正确'):
        return f"[{q}]\n填空: {s}\n知识点: {tag}\n时间: 2025-01-01T01:00:0{t}\n结果: {result}"
    a=event(1,'一个多边形的内角和是900°，边数为？')
    b=event(2,'八边形的内角和是多少度？',tag='几何')
    c=event(3,'已知等腰三角形的顶角是40°，底角是多少度？')
    d=event(4,'等腰三角形的底角是40°，求顶角。',tag='角')
    assert cross_candidates(a,[])==[] and cross_candidates(a,[b])[0]['pos']==1
    assert cross_candidates(c,[d])[0]['pos']==1
    assert not _signature("□÷7=4…□，最大值，7×4+7=35")
    assert not cross_candidates(a,[d]) and not cross_candidates(a,[b.replace('几何','空间')])
    assert not cross_candidates(a,[b.replace('[2]','[1]')])
    assert not cross_candidates(a,[b.replace('八边形','question_2-image_1八边形')])
    assert cross_candidates(a,[b,b.replace('正确','错误')])[0]['pos']==2
    assert cross_candidates(a,[b])==cross_candidates(a,[b.replace('正确','错误')])
    for bad in [[b.replace('00:03','00:04')],[b,b.replace('00:03','00:02')],[b+'\n金标: 伪造']]:
        try:
            cross_candidates(a,bad)
        except ValueError:
            continue
        raise AssertionError("accepted malformed or future history")
    return "passed"


def run(out):
    """Offline replay only. Read expert labels only after all suggestions are frozen."""
    import numpy as np
    base=Path("outputs/pa_opsd")
    e=base/"history_retrieval420_20261222_r1/embed01"
    p=base/"card_rank_20261222_r1/pool01"
    source=base/"live_harness_20261222_r1/pool01/public.jsonl"
    v4=base/"harness_rank_20261223_r1"
    pack=base/"teaching_v4_sft420_20261223_r1/pack01/v4"
    ecfg=_read(e/'config.json')
    assert ecfg['commit']==_read(p/'config.json')['model']
    hashes={e/'vectors.npy':_read(e/'status.json')['sha'],e/'stems.jsonl':_read(e/'status.json')['stems'],
            **{p/k:_read(p/'status.json')['hashes'][k] for k in ['extra.jsonl','extra.npy']}}
    assert all(_sha(k)==v for k,v in hashes.items())
    paths=[source,*hashes,Path(__file__),v4/'final02/train.jsonl',v4/'final02/dev.jsonl',
           pack/'sft420.jsonl',pack/'dev.jsonl',v4/'final_audit01/train.jsonl',v4/'final_audit01/dev.jsonl']
    _write(out/"config.json",dict(api=0,gpu=0,weights=ecfg['model_files']['model.safetensors'],
           commit=ecfg['commit'],inputs={str(t):_sha(t) for t in paths},tests=_test()))
    vectors=dict(zip(_rows(e/"stems.jsonl"),np.load(e/"vectors.npy"),strict=True))
    vectors.update(zip(_rows(p/"extra.jsonl"),np.load(p/"extra.npy"),strict=True))
    assert np.allclose(np.linalg.norm(np.stack(list(vectors.values())),axis=1),1)
    raw={t['sample_id']:t for t in _rows(source)}
    assert len(raw)==560
    by_key={}
    with (out/"proposals.jsonl").open("x",encoding="utf8") as f:
        for sid,z in raw.items():
            now,h=cc.unpack(z)
            assert len(h)==199
            extra=cross_candidates(now,h)
            a=vectors[stem(now)]
            scored=[dict(q=q,pos=j,bge=round(float(a@vectors[stem(t)]),6)) for q,j,t in _eligible(now,h)]
            top=max(scored,key=lambda v:(v['bge'],v['pos']),default=None)
            sim=[k for k in scored if extra and k['pos']==extra[0]['pos']]
            assert len(sim)==len(extra)
            row=dict(id=sid,extra=extra,similarity=sim,shadow_top=top,current=now,
                     added=[h[t['pos']-1] for t in extra],shadow_text=h[top['pos']-1] if top else None)
            by_key[sid]=row
            print(json.dumps(row,ensure_ascii=False),file=f)
    report=dict(proposals=_sha(out/'proposals.jsonl'),cached_texts=len(vectors))
    seen=set()
    with (out/"audit.jsonl").open("x",encoding="utf8") as f:
        for split,file,count in [('train','sft420',420),('dev','dev',140)]:
            baseline={r['id']:r for r in _rows(v4/f"final02/{split}.jsonl")}
            ref={r['id']:r for r in _rows(v4/f"final_audit01/{split}.jsonl")}
            order=_rows(pack/f"{file}.jsonl")
            assert len(order)==len(ref)==len(baseline)==count
            c=Counter()
            for i,x in enumerate(order,1):
                sid=x['id']
                assert sid not in seen
                seen.add(sid)
                v=baseline[sid]
                r=ref[sid]
                z=by_key[sid]
                now,h=cc.unpack(raw[sid])
                prev=v['positions']
                ext=[j['pos'] for j in z['extra']]
                panel=prev+ext
                assert v['public']==x['public'] and [h[j-1] for j in prev]==r['selected']
                assert len(set(panel))==len(panel) and panel[:len(prev)]==prev
                assert all(t in r['selected'] for t in r['needed'])
                before={fields(h[j-1])['qid'] for j in prev}
                after={fields(h[j-1])['qid'] for j in panel}
                g=set(r['ref'])
                assert before<=after and len(after)-len(before)==len(ext)
                c.update(n=1,old_events=len(prev),additions=len(ext),empty_before=not prev,
                         empty_if_added=not panel,refs=len(g),before_hits=len(g&before),
                         potential_hits=len(g&after),lost_original=len(before-after),needed=len(r['needed']),
                         shadow_top90=bool(z['shadow_top'] and z['shadow_top']['bge']>=.90),
                         shadow_top90_image=bool(z['shadow_top'] and z['shadow_top']['bge']>=.90
                             and 'image_' in now+z['shadow_text']))
                if ext:
                    j=ext[0]
                    t=h[j-1]
                    assert not set(fields(now)['concepts'])&set(fields(t)['concepts'])
                    assert fields(now)['date']>=fields(t)['date'] and t==z['added'][0]
                    c[z['extra'][0]['reason']]+=1
                    c['ties']+=fields(now)['date']==fields(t)['date']
                    c['also_bge_top']+=z['shadow_top']['pos']==j
                print(json.dumps(dict(split=split,row=i,**z,prev=prev,internal_pool=panel,refs=r['ref'],
                    original_events=r['selected'],before=sorted(g&before),potential=sorted(g&after)),ensure_ascii=False),file=f)
            report[split]=dict(c)
    assert set(raw)==seen
    _write(out/'status.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
