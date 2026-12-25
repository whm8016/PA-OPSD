"""Train-only annotated pairs. Unsupported links are left blank (not labelled false)."""
from collections import Counter
import re
from . import R,SRC,read,rows,lines,dump,sha,fixture,qid,card,header
from .cohort import stamp,oldq
from ..dk_joint42.history import archive
from ..education21.records import TABLE

def registry():
    pairs={}
    for l in (SRC/'links.tsv').read_text('utf8').splitlines():
        left,right,kind,bridge=l.split('\t')
        assert kind in ('换所求','换条件','同目标','共用一步')
        for a in left.split(','):
            for b in right.split(','):
                assert (a,b) not in pairs and bridge
                pairs[a,b]=(kind,bridge)
    return pairs

def pick(x,ev,table,pairs):
    ls=card(x)['可引用历史']
    assert ls==ev['visible']
    now=qid(x)
    assert len(ls)==len(set(map(oldq,ls))) and 1<=len(ls)<=4
    options=[]
    for h in ls:
        q=oldq(h)
        assert h in ev['prior'] and q!=now and stamp(h)<stamp(header(x))
        if (now,q) not in pairs or table[q]==table[now]: continue
        kind,bridge=pairs[now,q]
        options.append(dict(old=q,prior=h,success=h.endswith('正确'),time=stamp(h),
                            kind=kind,bridge=bridge,priority={'换所求':4,'同目标':3,'换条件':2,'共用一步':1}[kind]))
    # Select one concrete relationship. Do not use the target demonstration or any learner claims.
    return sorted(options,key=lambda z:(z['priority'],z['success'],z['time'],z['old']),reverse=True)

def build():
    pair=registry()
    docs=fixture('clean')
    past=archive(False)
    table={x['question_id']:x['cluster'] for x in rows(TABLE)}
    out=[]
    for i,((x,ev),y) in enumerate(zip(past,docs,strict=True),1):
        assert x['id']==y['id'] and y['public']==x['public']
        opt=pick(x,ev,table,pair)
        chosen=opt[0] if opt else None
        refs=set(re.findall(r'\[(\d+)\]',y['content']))
        out.append(dict(i=i,id=x['id'],q=qid(x),cluster=table[qid(x)],n_old=len(ev['visible']),
            choices=opt,selected=chosen,can_link=bool(opt),positive=any(v['success'] for v in opt),
            ce_refs=sorted(refs),ce_registered=bool(refs&{v['old'] for v in opt}),
            ce_same=bool(chosen and chosen['old'] in refs)))
    assert len(out)==128
    src=R/'targets'
    flat=src/'matches.jsonl'
    if not flat.exists():lines(flat,out)
    assert rows(flat)==out
    used={(x['q'],t['old']) for x in out for t in x['choices']}
    summary=dict(n=len(out),prior=sum(x['n_old'] for x in out),pairs=len(used),
            matches=sum(len(x['choices']) for x in out),selected=sum(x['can_link'] for x in out),
            kinds=dict(Counter(x['selected']['kind'] if x['selected'] else '空' for x in out)),
            any_success=sum(x['positive'] for x in out),selected_success=sum(bool(x['selected'] and x['selected']['success']) for x in out),
            ce_cites=sum(bool(x['ce_refs']) for x in out),ce_matched=sum(x['ce_registered'] for x in out),ce_same=sum(x['ce_same'] for x in out),
            source=sha(SRC/'links.tsv'),picks=sha(flat),clusters=sha(TABLE),version=sha(SRC/'links.py'))
    fp=src/'matches.json'
    if not fp.exists():dump(fp,summary)
    assert read(fp)==summary
    print(summary)
    return out
if __name__=='__main__':build()
