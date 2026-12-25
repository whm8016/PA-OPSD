"""Offline double reading for the discrete math and history extension.

Uses the two pre-shuffled packets written by readout.export. The reader never
receives the group key, the internal student ID, or the machine's verdict.
Only complete exports can enter agreement statistics. Never used for training.
"""
import re,sys,json,hashlib
from pathlib import Path
from collections import Counter
from . import S,R,rows,read,lines,dump,sha,hidden
from .plan import verify
from .readout import material,normalize
from .math_check import rubric
from .rating import TYPES

FIELDS='DHOKBL'
LABELS=('P','M','U','W')
FORM=S/'reviewer.html'
def id_for(c,r,signature):
    return hashlib.sha256(f'core26|{signature}|{c}|{r}'.encode()).hexdigest()[:20]

def make(blind,tag):
    hidden();verify()
    d,masked=material(blind)
    stamp=sha(d/'binding.json')
    key=read(d/'anonymous_index.json')
    criteria=rubric()
    n=read(d/'binding.json')['unique']
    assert len(key)==n==sum(len(x['answers']) for x in masked)
    out=R/tag;out.mkdir()
    tpl=FORM.read_text('utf8')
    assert tpl.count('__RAW__')==1
    mapping={};manifest={}
    for c in 'AB':
        items=rows(d/('reader_'+c)/'responses.jsonl')
        assert n==len(items) and {i['record'] for i in items}==set(key)
        payload=[]
        ids={}
        for x in items:
            rid=x['record'];i,j=key[rid];src=masked[i-1]
            assert src['answers'][j]==x['answer'] and x['image']==src['image']
            k=id_for(c,rid,stamp)
            assert k not in ids
            ids[k]=rid
            ref=None if x['image'] else criteria[src['q']]
            body={a:x[a] for a in ('problem','answer','history','outside','image')}
            # Full raw stems stay available for checking transcription. No timing metadata or problem answer label.
            stem=src['current'].split('知识点:')[0].split(']\n',1)[1].strip()
            assert normalize(stem)==body['problem']
            payload.append(dict(key=k,ref=ref,stem=stem,**body))
        pack=dict(form=c,stamp=stamp,items=payload)
        content=json.dumps(pack,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
        assert not re.search(r'"(arm|_key|student_id|learner|verdict|scores|grade|local|id|record)"\s*:',content)
        page=out/('独立判读'+c+'.html')
        page.write_text(tpl.replace('__RAW__',content),'utf8')
        manifest[page.name]=sha(page)
        mapping[c]=ids
    assert not set(mapping['A'])&set(mapping['B']) and list(mapping['A'].values())!=list(mapping['B'].values())
    assert set(mapping['A'].values())==set(mapping['B'].values())==set(key)
    dump(out/'binding.json',dict(audience='internal reviewer pairing; never send this file to reviewers',stamp=stamp,blind=blind,index=mapping))
    count=sum(not masked[i-1]['image'] for i,j in key.values())
    dump(out/'verified.json',dict(plan=sha(R/'plan.json'),html=sha(FORM),code=sha(__file__),n=n,
        text=count,image=n-count,learners=140,slots=1120,files=manifest,blind=stamp,api=0,
        binding=sha(out/'binding.json'),readers_completed=0,status='blank instruments only'))
    print(n,'unique responses. Readers have not been scored.')

def clean(s):
    return re.sub(r'\s+','',s)
def validate_response(x,text,image):
    assert isinstance(x,dict) and set(x)=={'math','flags','sub','quote','note'}
    assert all(isinstance(a,str) for a in x.values())
    math=x['math'];f=x['flags']
    assert math in (('I',) if image else LABELS)
    assert len(set(f))==len(f) and not set(f)-set(FIELDS)
    assert not (math=='W' and 'D' in f)
    assert x['note'].strip() and len(x['note'])<=4096 and len(x['quote'])<=4096
    if math=='M':
        assert x['sub'] in TYPES and clean(x['quote'])
    else:assert not x['sub']
    if x['quote'].strip():assert clean(x['quote']) in clean(text)
    return dict(math=math,sub=x['sub'],**{k:int(k in f) for k in FIELDS},
                error=int(math=='M'),step=int(math=='P' and 'D' not in f),
                history_error=int(any(k in f for k in 'HOK')),grounded=int('L' in f and not any(k in f for k in 'HOKB')))

def agreement(x,y):
    assert len(x)==len(y)>0
    n=len(x);labels=sorted(set(x)|set(y));a=Counter(x);b=Counter(y)
    conf=Counter(zip(x,y,strict=True))
    same=sum(conf[k,k] for k in labels)
    exp=sum(a[k]*b[k] for k in labels)
    kappa=(same*n-exp)/(n*n-exp) if exp<n*n else None
    return dict(n=n,matching=same,observed=same/n,kappa=kappa,labels=labels,
                matrix=[[conf[i,j] for j in labels] for i in labels])

def verify_export(export,tag,stamp,lookup,records):
    assert set(export)=={'form','stamp','marks'} and export['form']==tag and export['stamp']==stamp
    a=export['marks']
    assert set(a)==set(lookup),'both independent readers must cover the complete frozen packet'
    out={}
    for k,data in a.items():
        rid=lookup[k];src=records[rid]
        out[rid]=(validate_response(data,src['answer'],src['image']),data)
    assert set(out)==set(records)
    return out

def compare(home,tag,one,two):
    hidden();verify()
    base=R/home
    v=read(base/'verified.json')
    assert v['plan']==sha(R/'plan.json') and v['binding']==sha(base/'binding.json')
    assert all(sha(base/p)==dig for p,dig in v['files'].items())
    info=read(base/'binding.json')
    d,_=material(info['blind'])
    assert v['blind']==info['stamp']==sha(d/'binding.json')
    dest=R/tag;dest.mkdir()
    assert all(re.fullmatch('[a-z0-9_]+',c) for c in (one,two))
    files=[base/(one+'.json'),base/(two+'.json')]
    for p in files:assert p.parent==base and p.name not in ('verified.json','binding.json') and p.is_file()
    assert files[0]!=files[1] and sha(files[0])!=sha(files[1])
    rec={x['record']:x for x in rows(d/'reader_A/responses.jsonl')}
    a,b=[verify_export(read(p),c,info['stamp'],info['index'][c],rec) for p,c in zip(files,'AB',strict=True)]
    assert v['n']==len(a)==len(b)
    text=[k for k,r in rec.items() if not r['image']]
    assert len(text)==v['text']
    stat={};flag=[]
    for f in ('math','error','step',*FIELDS,'history_error','grounded'):
        ids=text if f in ('math','error','step') else list(rec)
        stat[f]=agreement([a[k][0][f] for k in ids],[b[k][0][f] for k in ids])
    for k,item in rec.items():
        diff=[f for f in ('math','sub',*FIELDS) if a[k][0][f]!=b[k][0][f]]
        if diff:flag.append(dict(fields=diff,item=item,A=a[k][1],B=b[k][1]))
    lines(dest/'disagreements.jsonl',flag)
    dump(dest/'agreement.json',stat)
    dump(dest/'verified.json',dict(n=len(rec),files={p.name:sha(p) for p in dest.iterdir()},
         paired=[sha(p) for p in files],packet=sha(base/'verified.json'),api=0,
         adjudication_needed=len(flag),script=sha(__file__),scope='distinct texts per learner, not arm-level estimates'))
    print('n',len(rec),'disagreements',len(flag))
if __name__=='__main__':{'make':make,'compare':compare}[sys.argv[1]](*sys.argv[2:])
