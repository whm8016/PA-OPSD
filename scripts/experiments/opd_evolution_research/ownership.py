"""Exploratory lower-level audit: exact quote attributed to the student but absent in speech."""
from .common import *
import re,unicodedata,difflib
from collections import Counter
def norm(s):
    return re.sub(r'[\s$*，。；：、,:;「」“”‘’]','',unicodedata.normalize('NFKC',s)).lower().replace('−','-')
def quotes(s):
    # This is an explicit-quote test only. Absence here is not proof of grounded speech.
    return [m.group(1) for m in re.finditer(r'你(?:刚才|之前|当时|原来)?(?:说|写|算出|列出|提到)(?:过|了|的)?[：:是]*[“「‘]([^”」’\n]{3,75})[”」’]',s)]
def longest(q,n):
    p=difflib.SequenceMatcher(None,q,n,autojunk=False).find_longest_match()
    return q[p.a:p.a+p.size]
def run(out,stage,bank):
    lookup={q['idx']:q for q in rows(use(bank,'observations.jsonl'))}
    pulls=rows(use(stage,'samples.jsonl'))
    obs=[]
    for r in pulls:
        z=lookup[r['idx']]
        given=z['prefixes'][r['k']]['text'];note=z['annotation']['note']
        visible=''.join(m['content'] for m in z['public'])+given
        audit=[]
        for quote in quotes(r['text']):
            q=norm(quote);old=norm(visible);n=norm(note)
            overlap=longest(q,n)
            if len(q)<4:continue
            strict=q in n and q not in old
            near=len(overlap)>=6 and overlap not in old
            if strict or near:
                audit.append(dict(quote=quote,match=overlap,strict=strict,note=note))
        obs.append(dict(idx=r['idx'],q=r['q'],u=r['u'],k=r['k'],arm=r['arm'],code=r['code'],given=given,
                        quotes=quotes(r['text']),audit=audit,strict=int(any(t['strict'] for t in audit)),
                        near=int(bool(audit)),text=r['text']))
    lines(out/'samples.jsonl',obs)
    lines(out/'inspect.jsonl',[r for r in obs if r['near']])
    stats={a:dict(n=len([x for x in obs if x['arm']==a]),attribution=sum(bool(x['quotes']) for x in obs if x['arm']==a),
           short=sum(x['strict'] for x in obs if x['arm']==a),any_match=sum(x['near'] for x in obs if x['arm']==a))
        for a in 'PNM'}
    write(out/'stats.json',stats)
    print(stats)
    for t in obs:
        if t['near']:print(t['arm'],t['q'],t['k'],t['code'],t['strict'],t['audit'][0]['quote'],t['audit'][0]['match'])
