"""Preserve validated original clauses. Every direct reuse is from the very same row."""
from . import *
from .revisions import draft,restore
from .editor import edits
from ..dk_teacher128.evidence import result, date
from collections import Counter

def patterns():
    out={}
    for f in sorted(SRC.glob('retain*.tsv')):
        for s in f.read_text('utf8').splitlines():
            k,reason,*instructions=s.replace('↵','\n').split('|')
            assert int(k) not in out
            out[int(k)]=reason,instructions
    assert sorted(out)==list(range(1,129))
    return out

def restore_clauses(row,z,instructions):
    raw=row['R0']
    buf=''
    for ins in instructions:
        if ins=='$': buf+=raw
        elif ins=='@':buf+=z['opening']
        elif ins=='%':buf+=z['R3']
        elif ins.startswith('!'):buf+=ins[1:]
        elif ins.startswith('~'):
            _,lo,hi=ins.split('~')
            left=raw.index(lo) if lo else 0
            right=raw.index(hi,left) if hi else len(raw)
            assert right>left
            buf+=raw[left:right]
        elif ins.startswith('='):
            a,b=ins[1:].split('=>')
            assert a and buf.count(a)==1,(row['i'],ins)
            buf=buf.replace(a,b)
        else:raise ValueError(ins)
    assert buf.strip() and '<|' not in buf and '=>' not in buf
    return buf.strip()

# Several original replies cite a different, verified example or more than one record.
# Keep both the evidence used in the demonstration and that in the teacher side.
CITES={3:['3816','3813'],5:['1102'],50:['3251','4325'],52:['442','1323'],
       58:['2388','2274'],89:['2282','2418'],94:['3647'],107:['2283'],116:['2422'],126:['4936']}
# For five students the original draft and new teacher cited different verified records.
# Use one and the same episode on both paths. Never copy demonstration content to the teacher.
ALIGN={
 5:('转送发卡后姐姐还多3个','两题都是一个人给另一个人。旧题中送出以后仍然多，这次给完以后反而少。'),
 94:('商13余27时求被除数的最小值','两题都能根据商和余数表示被除数。旧题中除数一定大于27，不能照用题末那个把27当除数的算式。这次还要看四个数的和。'),
 107:('已知平行四边形的面积和高求底','旧题用面积和高求对应的底，这次要先认清对应的底再求高。'),
 116:('商20余8时求被除数的最小值','两题都要先由余数确定可能的最小除数。'),
 126:('商20余8时求除数和被除数的最小值','两题都能根据商和余数表示被除数。这次还要分清四个数的和与两个数的和。')
}
def align(t,z):
    i=t['i']
    if i in ALIGN:
        label,bridge=ALIGN[i]
        h,=z['ce_proof']
        assert z['proof']['old']!=h['old']
        a=z['T3'].splitlines()
        assert a[1].startswith('学情依据：') and a[2].startswith('两题联系：')
        a[1]=f'学情依据：[{h["old"]}] 当次{h["result"]}。题意为“{label}”。'
        a[2]='两题联系：'+bridge
        z['before_alignment']=z['proof']
        z.update(proof=dict(**h,selection='align',label=label,bridge=bridge),T3='\n'.join(a))
        z['teacher_diff']=edits(t['T2'],z['T3'])
    assert (not z['ce_proof'] and not z['proof']) or z['proof']['record'] in [h['record'] for h in z['ce_proof']]
    return z

def witnesses(t):
    key=t['i']
    expected=CITES.get(key,[t['link']['old']] if t['link'] else [])
    out=[]
    for name in expected:
        h,=[s for s in t['history'] if s.splitlines()[0]==f'[{name}]']
        assert date(h)<date(t['header']) and name!=t['q']
        out.append(dict(old=name,result=result(h),record=h,record_sha=digest(h)))
    return out

def compose(strict=True):
    operations=patterns()
    out=[]
    for t,z in zip(cases(),draft(),strict=True):
        i=t['i']
        why,op=operations[i]
        try:
            s=restore_clauses(t,z,op)
        except (ValueError,AssertionError) as exc:
            if strict: raise ValueError(i,op) from exc
            print('failed',i,str(exc)[:150],[(q[:30],q.split('~')[1:]) for q in op if q.startswith('~') and any(a and a not in t['R0'] for a in q.split('~')[1:])])
            continue
        orig=t['R0']
        typ='unchanged' if s==orig else 'replace' if op==['%'] else 'partial'
        z.update(checked_R2=z.pop('R3'),checked_R2_body=z.pop('body'),method=typ,R3=s,patch=why,
                 ce_proof=witnesses(restore(t)),from_R0=edits(orig,s))
        z['through_repair']=edits(z['checked_R2'],s)
        out.append(align(t,z))
    return out

if __name__=='__main__':
    z=compose(False)
    print(Counter(t['method'] for t in z))
