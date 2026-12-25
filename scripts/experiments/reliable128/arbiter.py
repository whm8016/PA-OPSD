"""Reconcile risk flags with the reviewer decisions recorded in the TSV ledgers.

No automatic majority vote. Treat a previously unmarked risk, or a lost usable step,
as blocking until an explicit reading is recorded. Store even disputed and unlocated quotes.
"""
from . import *
from .local import flags
from .requests import consumed,getjobs,complete,attempts
from .judge import votes,controls,unpack
from .guard import check,short_check
from .preserve import compose
from collections import Counter
import sys

ARMS=('R0','R1','R2','R3','T0','T2','T3')
RISK='HPSMVAI'
A1=('R0','R1','R2','T0','T2')
A2=('R0','R3','T0','T3')
def raw(v):
    return flags(''.join(u['tag'] for u in v['issues'])+('L' if v['L'] else '')+('N' if v['N'] else ''))

def reviewer():
    m=read(R/'desk01/manifest.json')
    assert m['desk']==sha(R/'desk01/initial.jsonl')
    assert all(sha(SRC/k)==v for k,v in m['files'].items())
    local={t['i']:t for t in rows(R/'desk01/initial.jsonl')}
    seen=set()
    for f in sorted(SRC.glob('evidence_notes*.tsv')):
        for line in f.read_text('utf8').splitlines():
            n,transfer,ce,te,reason=line.split(' ',4)
            i=int(n)
            assert i not in seen and transfer in ('同','比','空') and reason
            seen.add(i)
            local[i].update(transfer=transfer,R3=flags(ce),T3=flags(te),edit_review=reason)
    assert seen==set(range(1,129))
    return local

def notes(round_no):
    data={}
    for path in sorted(SRC.glob(f'resolve{round_no}*.tsv')):
        for line in path.read_text('utf8').splitlines():
            n,k,watched,decision,reason=line.strip().split(' ',4)
            key=(int(n),k)
            assert key not in data and (k in (A1 if round_no==1 else A2)) and len(reason)>6,key
            assert set(watched)<=set(RISK+'NL-')
            assert decision=='-' or decision.startswith(('+','!'))
            if decision!='-':flags(decision[1:])
            data[key]=dict(seen=watched,action=decision,why=reason)
    return data

def apply_reading(tag,s):
    if s=='-':return tag
    if s.startswith('+'):return flags(tag+s[1:])
    if s.startswith('!'):return flags(s[1:])
    raise ValueError(s)

def reconcile(round_no,base,strict=True):
    v,fail=votes('blind'+str(round_no))
    if strict:assert len(v)==128 and not fail,(len(v),fail)
    sheets=notes(round_no)
    issues=[];result=[]
    for i,p in v.items():
        x=base[i]
        tagset={k:x[k] for k in ARMS}
        audits={}
        for k in (A1 if round_no==1 else A2):
            verdict=raw(p[k])
            prev=x[k]
            desk=sheets.get((i,k))
            flagged=(set(verdict)-set(prev)) & set(RISK)
            if 'N'in prev and 'N'not in verdict:flagged.add('N')
            if strict and flagged:assert desk and flagged<=set(desk['seen']),(i,k,flagged)
            if flagged and (not desk or not flagged<=set(desk['seen'])):
                issues.append((i,k,flags(''.join(flagged)),p[k]['issues']))
            if desk:tagset[k]=apply_reading(prev,desk['action'])
            audits[k]=dict(before=prev,blind=verdict,post=tagset[k],reason=desk,
                            disagreements=flags(''.join(set(verdict)^set(prev))),
                            additional_review=flags(''.join(flagged)),issues=p[k]['issues'])
        if round_no==2:
            for k in ['R1','R2','T2']:
                assert tagset[k]==x[k]
        result.append(dict(i=i,q=x['q'],**tagset,blind=audits,source=x['source'],picture=x['picture'],
                     prior=x['prior'],transfer=x['transfer'],path=p['path'],sha=p['sha']))
    if strict:
        assert sorted(r['i'] for r in result)==list(range(1,129))
        for i,k in sheets:assert i in v and k in v[i]
    return result,issues,fail

def stage1():
    d=R/'repair01'
    desk=reviewer()
    data,missing,errors=reconcile(1,desk)
    assert not errors and not missing
    draft=compose()
    audit=check(draft)
    for t,z,r in zip(cases(),draft,audit,strict=True):
        i=t['i']
        assert i==r['i']==z['i']
        assert (desk[i]['transfer']!='空')==r['shared']
        assert not set('HPSMVA')&(set(desk[i]['R3'])|set(desk[i]['T3']))
    prev=rows(R/'blind1/texts.jsonl')
    assert all(set(r)=={'i',*A1} for r in prev)
    assert len(data)==len(prev)==len(audit)==128
    control=[dict(i=t['i'],**controls(t)) for t in cases()]
    # Score each string using its evidence alone, without the answer key or another string.
    parsed=[]
    for t,c in zip(cases(),control,strict=True):
        a,b=short_check(t,c['positive']),short_check(t,c['negative'])
        parsed.append(dict(i=t['i'],positive=a,negative=b,valid=(a=='OK' and b==c['kind'])))
    d.mkdir(exist_ok=True)
    src=[SRC/'arbiter.py',SRC/'guard.py',SRC/'preserve.py',SRC/'revisions.py',
        *sorted(SRC.glob('evidence_notes*.tsv')),*sorted(SRC.glob('retain*.tsv')),*sorted(SRC.glob('resolve1*.tsv'))]
    meta=dict(draft=freeze(d,'draft.jsonl',draft),guards=freeze(d,'guards.jsonl',audit),
              desk=freeze(d,'local.jsonl',list(desk.values())),round1=freeze(d,'round1.jsonl',data),
              control=freeze(d,'control.jsonl',control),program_read=freeze(d,'program_read.jsonl',parsed),
              rules=sha(R/'局部修订执行说明.md'),inputs=sha(R/'blind1/manifest.json'),
              calls_before_round2=len(consumed()),scripts={s.name:sha(s) for s in src},notes=sha(R/'desk01/manifest.json'),
              methods=dict(Counter(z['method'] for z in draft)),contacts=dict(Counter(t['transfer'] for t in desk.values())),
              n=len(data))
    freeze(d,'manifest.json',meta)
    print('frozen',len(data),meta['draft'],meta['methods'],meta['contacts'])
    print('first reader', {k:dict(Counter(''.join(x[k] for x in data))) for k in ARMS})

def pending(round_no):
    base=reviewer() if round_no==1 else {t['i']:t for t in rows(R/'repair01/round1.jsonl')}
    z,more,errors=reconcile(round_no,base,False)
    print('checked',len(z),'malformed',errors)
    for i,k,t,q in more:
        print(i,k,t,' '.join(a['tag']+('!' if not a['located'] else '')+a['quote']+' '+a['why'] for a in q if a['tag'] in t))

def first():
    d=R/'repair01'
    meta=read(d/'manifest.json')
    fields={'draft':'draft','round1':'round1','guards':'guards','control':'control','program_read':'program_read','desk':'local'}
    for k,p in fields.items():assert meta[k]==sha(d/(p+'.jsonl')),k
    assert all(sha(SRC/k)==v for k,v in meta['scripts'].items())
    assert sha(R/'blind2/challenge.jsonl')==meta['control']
    templates=rows(d/'draft.jsonl')
    prev=rows(d/'round1.jsonl')
    assert len(prev)==len(templates)==128
    assert compose()==templates and check(templates)==rows(d/'guards.jsonl')
    assert reconcile(1,reviewer())[0]==prev
    return templates,prev

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='freeze': stage1()
    elif sys.argv[1]=='pending':pending(int(sys.argv[2]))
    else:raise ValueError('usage: freeze or pending 1/2')
