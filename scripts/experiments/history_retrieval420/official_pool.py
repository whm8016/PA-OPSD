"""LongTutor official positional prefix. No target, memory answers or teacher fields in the selection path."""
import json,sys,math,re
from collections import Counter
from itertools import pairwise
from pathlib import Path
import numpy as np
from scipy.special import softmax
from ..opd_evolver import conditional_memory as mem
from .live import cc,fields,matrix,shared,atoms,profile,relation,packet,diagnose,messages,NAMES,SLOT
from .live_gpu import ROOT,sha,dump,rows,read
from .cardpool import lines
import joblib

# Based on method_retrieval.ranked and live.core. Equal timestamp is eligible in both
# lexical and tag ranking. Later sequence position wins a tie between equal scores.
def ranked(row, limit=3):
    current = fields(row["question_info"])
    query = set(pairwise(mem.stem(row["question_info"])))
    tags = set(current["concepts"])
    candidates = []
    df = Counter()
    for i, text in enumerate(row["history_info"], 1):
        old = fields(text)
        if (
            old["date"] is None
            or current["date"] is None
            or old["date"] > current["date"]
        ):
            raise ValueError("Invalid time")
        if (
            old["qid"] == current["qid"]
            or not old["qid"]
            or old["result"] not in ("正确", "错误")
        ):
            continue
        terms = Counter(pairwise(mem.stem(text)))
        df.update(terms.keys())
        oldtags = set(old["concepts"])
        overlap = len(tags & oldtags) / max(1, len(tags | oldtags))
        candidates.append((i, old["qid"], old["date"], overlap, terms))
    n = len(candidates)
    avg_len = sum(t.total() for *_, t in candidates) / max(1, n)
    lexical, by_tag = [], []
    for i, qid, when, overlap, terms in candidates:
        norm = 1.2 * (0.25 + 0.75 * terms.total() / max(1, avg_len))
        weight = sum(
            math.log1p((n - df[t] + 0.5) / (df[t] + 0.5))
            * terms[t]
            * 2.2
            / (terms[t] + norm)
            for t in sorted(query & terms.keys())
        )
        if weight > 0:
            lexical.append((weight, when, i, qid))
        if overlap > 0:
            by_tag.append((overlap, when, i, qid))

    def top(scores):
        hits = {}
        for score, _when, pos, qid in sorted(scores, reverse=True):
            hits.setdefault(qid, {"qid": qid, "position": pos, "score": score})
            if len(hits) == limit:
                break
        return list(hits.values())

    tag_rank, text_rank = top(by_tag), top(lexical)
    combined = {}
    for index in range(limit):
        for ranking in (text_rank, tag_rank):
            if index < len(ranking):
                record = ranking[index]
                combined.setdefault(record["qid"], record)
    return {
        "knowledge_overlap": tag_rank,
        "bm25": text_rank,
        "alternating": list(combined.values())[:limit],
    }

def core(cur,hist):
    # Equivalent to harness.features on the already-filtered prefix.
    raw = {"history_info": hist, "question_info": cur}
    base = ranked(raw, 3)
    c = fields(cur)
    H = list(map(fields, hist))
    if any(h["date"] > c["date"] for h in H):
        raise ValueError("future")
    tags = set(c["concepts"])
    g, ops = atoms(cur)
    N = len(hist)
    freq = Counter(h["qid"] for h in H)
    pool = []
    for i, (s, h) in enumerate(zip(hist, H, strict=True), 1):
        days = (c["date"] - h["date"]).total_seconds() / 86400
        if days < 0 or h["qid"] == c["qid"] or h["result"] not in ("正确", "错误"):
            continue
        b = set(h["concepts"])
        u, v = atoms(s)
        sim = shared(tags, b)
        lex = shared(g, u)
        right = int(h["result"] == "正确")
        dt = math.log1p(days)
        pool.append(
            {
                "pos": i,
                "q": h["qid"],
                "unique": freq[h["qid"]] == 1,
                "x": [
                    sim,
                    lex,
                    shared(ops, v),
                    int(bool(tags & b)),
                    right,
                    dt,
                    math.log(1 + N - i),
                    int(
                        bool(
                            c["concepts"]
                            and h["concepts"]
                            and c["concepts"][-1] == h["concepts"][-1]
                        )
                    ),
                    len(tags & b) / max(1, len(tags)),
                    len(g & u) / max(1, len(g)),
                    sim * right,
                    lex * right,
                    sim * lex,
                    sim / (1 + days),
                    lex / (1 + days),
                    int(s.splitlines()[1][:2] == cur.splitlines()[1][:2]),
                    int(i == N),
                    int(sim == 1),
                ],
            }
        )
    return pool,matrix(dict(pool=pool,base={k:[t['position'] for t in v] for k,v in base.items()}))

def prefix(row,mode='official'):
    if mode not in ('official','strict'):raise ValueError('Expected official or strict')
    if 'messages' in row:
        if [m['role'] for m in row['messages'][:2]]!=['system','user']:raise ValueError('Invalid roles')
        cur,h=cc.unpack(row)
    else:cur,h=row['question_info'],row['history_info']
    now=fields(cur)
    if not now['qid'] or not now['date']:raise ValueError('Missing current ID/time')
    seen=None
    past=[]
    for text in h:
        f=fields(text)
        if not f['date'] or f['date']>now['date'] or not f['qid'] or f['result'] not in ('正确','错误'):
            raise ValueError('Invalid history event or future record')
        if seen and f['date']<seen:raise ValueError('History must be in source order')
        seen=f['date']
        if mode=='official' or seen<now['date']:past.append(text)
    return cur,past

def prepare(row,paths,mode='official'):
    cur,h=prefix(row,mode)
    now=fields(cur)
    hist=[fields(t) for t in h]
    tags=set(now['concepts'])
    rel=[t for t in hist if tags.intersection(t['concepts'])]
    same=[fields(t) for t in h if tags.intersection(fields(t)['concepts']) and cc.kind(t)==cc.kind(cur)]
    card={'相关作答数':len(rel),'正确数':sum(t['result']=='正确' for t in rel),
          '距最近相关作答天数':(now['date']-rel[-1]['date']).days if rel else None,
          '同题型相关历史':[sum(t['result']=='正确' for t in same),len(same)]}
    p,x=core(cur,h)
    q=profile(cur,paths)
    z=np.array([relation(q,profile(h[t['pos']-1],paths)) for t in p]).reshape(-1,9)
    v,_=packet.router.qp.vector({'messages':[{},dict(content='### INTERACTION HISTORY\n'+'\n\n'.join(h)+'\n\n### CURRENT QUESTION\n'+cur+'\n\n### MEMORY QUERIES\n')]})
    return dict(id=row.get('sample_id',str(row.get('uid','new'))),now=cur,h=h,pool=p,x=np.column_stack([x,z]),
                v=v,card=card,tied=[i for i,t in enumerate(hist,1) if t['date']==now['date']])

def run(out):
    src=ROOT/'pool01'
    raw=rows(src/'public.jsonl')
    paths=read(src/'paths.json')
    checked=rows(out.parent/'source02/verified.jsonl')
    assert len(checked)==len(raw)==560
    dump(out/'config.json',dict(input=sha(src/'public.jsonl'),paths=sha(src/'paths.json'),code=sha(Path(__file__)),features=NAMES,api=0))
    records=[]
    for i,(x,c) in enumerate(zip(raw,checked)):
        r=prepare(x,paths)
        assert len(r['h'])==199 and r['id']==c['id'] and r['tied']==c['same_positions']
        assert len(r['pool'])==sum(fields(t)['qid']!=c['qid'] for t in r['h'])
        assert r['x'].shape==(len(r['pool']),35)
        records.append(r)
        if i%100==0:print(i,flush=True)
    joblib.dump(records,out/'features.joblib',compress=2)
    dump(out/'status.json',dict(n=len(records),pool=sha(out/'features.joblib'),candidates=sum(len(x['pool']) for x in records)))
if __name__=='__main__':run(Path(sys.argv[1]))
