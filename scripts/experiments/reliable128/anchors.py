"""Locate at least one primary-source quotation per flagged category on R0 / T0.
Link character offsets to archived *old* CE loss positions, without treating tokens as causes.
"""
import re
from . import *
from .arbiter import reviewer,notes,apply_reading,RISK
from ..tutor_harness20.design import tokenizer
from collections import defaultdict,Counter

def read_anchors():
    a=defaultdict(list)
    for f in sorted(SRC.glob('anchor*.tsv')):
        for line in f.read_text('utf8').splitlines():
            pos,*words=line.split(' ')
            assert pos[-1] in 'RTB' and 1<=int(pos[:-1])<=128
            for role in ('RT' if pos[-1]=='B' else pos[-1]):
                for hit in words:
                    assert hit[:1] in RISK and len(hit)>2
                    a[int(pos[:-1]),role+'0'].append((hit[0],hit[1:]))
    return a

def normalize(text):
    ix=[i for i,c in enumerate(text) if c not in '*$' and not c.isspace()]
    return ''.join(text[i] for i in ix),ix

def locate(text,quote):
    x,ix=normalize(text)
    s=normalize(quote)[0]
    assert s and s in x,quote
    a=x.index(s);b=a+len(s)-1
    return ix[a],ix[b]+1

def sentence(text,left,right):
    a=max([m.end() for m in re.finditer(r'[。！？\n]',text[:left])]+[0])
    if text[right-1] in '。！？\n':b=right
    else:
        m=re.search(r'[。！？\n]',text[right:])
        b=right+m.end() if m else len(text)
    return dict(begin=a,end=b,text=text[a:b])

def match(text,tag,anchor,model=None):
    left,right=locate(text,anchor)
    row=dict(tag=tag,quote=text[left:right],chars=[left,right],sentence=sentence(text,left,right))
    if model:
        enc=tokenizer().encode(text,add_special_tokens=False)
        assert enc.ids+[151645]==model['gold']
        tok=[j for j,(a,b) in enumerate(enc.offsets) if b>left and a<right]
        assert tok and all(model['ce_gradient'][j]>0 for j in tok)
        p=len(model['prompt'])-1
        row.update(ce=[tok[0],tok[-1]+1],logit=[p+tok[0],p+tok[-1]+1],positive=len(tok))
    return row

def anchors(labelset,strict=True):
    ref=read(R/'replay01/manifest.json')
    path=Path(ref['rollouts'])
    assert ref['log']==sha(path)
    dat={r['id']:r for r in rows(path)}
    old17={t['i']:t for t in rows(OLD/'trace01/positions.jsonl')}
    keys=read_anchors()
    data=[];issues=[]
    for t in cases():
        i=t['i']
        l=labelset[i]
        a=dict(i=i,source=t['source'])
        rol=dat[t['id']]
        assert rol['gold']==ids(t['R0'])+[151645]
        for k in ('R0','T0'):
            raw=t[k]
            hits=keys[(i,k)]
            needed=set(l[k])&set(RISK)
            provided={f for f,x in hits}
            if needed!=provided:issues.append((i,k,'missing',needed-provided,'extra',provided-needed))
            a[k]=[]
            for name,h in hits:
                try:q=match(raw,name,h,rol if k=='R0' else None)
                except AssertionError:
                    issues.append((i,k,'quote',h));continue
                a[k].append(q)
        if i in old17:
            f=old17[i]
            assert t['R0']==f['old_target'] and t['q']==f['current'] and l['prior']=='AA'
            quote=match(t['R0'],'P',f['original']['text'],rol)
            assert quote['positive']==f['original']['n']
            a['original17']=quote
        data.append(a)
    if strict:assert not issues,issues
    else:print('not resolved',issues)
    return data

def summary(data):
    def stats(sub):
        n=Counter()
        for a in data:
            union=set()
            for hit in a['R0']:
                if hit['tag'] in sub:union.update(range(*hit['ce']))
            n['people']+=int(bool(union))
            n['ce_tokens']+=len(union)
        return dict(n)
    return {k:stats(k) for k in ['P','HPS','M','HPSM','HPSMVA','I']}|dict(
      old17=sum('original17' in x for x in data),old17_tokens=sum(x.get('original17',{}).get('positive',0) for x in data),
      ce_quotes=sum(len(x['R0']) for x in data),teacher_quotes=sum(len(x['T0']) for x in data))

if __name__=='__main__':
    base=reviewer()
    for (i,k),v in notes(1).items():base[i][k]=apply_reading(base[i][k],v['action'])
    data=anchors(base,False)
    print(summary(data))
