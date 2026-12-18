"""Auditable cross-pupil transfers, using exact original token slices."""
from pathlib import Path
import re,sys,random,shutil
from .exposure import PRE,TOK
from ..tutor_repair.task import read,rows,write,add,digest,split,facts,H,q
from tokenizers import Tokenizer
RX=re.compile(r'^小同学，之前的\[(\d+)\]你做(对|错)了。')

def bounds(tok,raw,fragment):
    text=raw['content']
    assert fragment in text and text.count(fragment)==1,(fragment,text)
    a=text.index(fragment)
    pre=text[:a]
    def boundary(prefix):
        if not prefix:return 0
        return next((k for k in range(1,len(raw['tokens'])+1) if tok.decode(raw['tokens'][:k],skip_special_tokens=False)==prefix),None)
    i,j=boundary(pre),boundary(pre+fragment)
    assert i is not None and j is not None and i<j,(fragment,i,j)
    step=raw['tokens'][i:j]
    assert tok.decode(step,skip_special_tokens=False)==fragment
    return i,j,step

def check(out):
    assert read(out/'returned.json')['rc']=='0'
    assert digest(out/'return.tar')==read(out/'returned.json')['sha']
    f=out/'result'
    assert all(digest(f/k)==v for k,v in read(f/'done.json')['hashes'].items())
    assert read(f/'config.json')['parent']==read(PRE/'fit01/result/live3_receipt.json')['sha']
    if out.name=='capture02':
        assert read(f/'done.json')['entry']==digest(Path(__file__).with_name('capture.py'))
    else:assert read(f/'setup.json')['entry']==digest(Path(__file__).with_name('learn.py'))
    return f

def readout(root,src):
    f=check(root/src)
    data=rows(root/'panel01/train.jsonl')
    cases={t['id']:t for t in data}
    file=f/('initial.jsonl' if src=='capture02' else 'next.jsonl')
    actor=rows(file)
    assert len({v['id'] for v in actor})==len(actor)
    if src=='capture02':assert [t['id'] for t in data]==[r['id'] for r in actor]
    assert all(t['prompt']==cases[t['id']]['prompt'] for t in actor)
    return {cases[v['id']]['i']:v for v in actor},digest(file)

def truth(t,text):
    m=RX.match(text)
    if not m:return None
    if m[1] not in facts(t)[1 if m[2]=='对' else 2]:return None
    return m[0]

def choose(pool,k,n):
    p=pool[:]
    random.Random(1216+k).shuffle(p)
    p.sort(key=lambda x:['AM','M','A'].index(x['reason']))
    seen=set();head=[];tail=[]
    for x in p:
        (tail if x['current'] in seen else head).append(x)
        seen.add(x['current'])
    return (head+tail)[:n]

def prepare(out,source,feedback):
    out.mkdir()
    root=out.parent
    train=rows(root/'panel01/train.jsonl')
    people={t['i']:t for t in train}
    initial,_=readout(root,'capture02')
    actual,sha=readout(root,source)
    tok=Tokenizer.from_file(str(TOK))
    hints=read(root/'hints.json')
    available={}
    for key,h in hints.items():
        i=h['donor'];r=people[i]
        assert r['current']==key and r['role']!='confirm'
        a,z,step=bounds(tok,initial[i],h['hint'])
        assert not re.search(r'\[\d+\]|当时|之前|那道题|上次',h['hint'])
        available[key]=dict(**h,a=a,b=z,step=step)
    judgments=read(root/feedback)
    learners=[v['i'] for v in train if v['current'] in hints and v['role']!='confirm' and v['i']!=hints[v['current']]['donor']]
    assert set(map(int,judgments))==set(learners),set(map(int,judgments))^set(learners)
    pool=[]
    for i in learners:
        t=people[i];v=actual[i]
        why,reason=judgments[str(i)]
        assert why in ['A','M','AM','ok','unclear','invalid'] and reason
        sentence=truth(t,v['content'])
        if not sentence or why not in ['A','M','AM']:continue
        j,k,prefix=bounds(tok,v,sentence)
        assert j==0 and t['role']!='confirm'
        donor=available[t['current']]
        pool.append(dict(i=i,prompt=t['prompt'],current=t['current'],origin=source,hash=sha,reason=why,
            why=reason,prefix=prefix,sentence=sentence,**donor))
    write(out/'pool.json',pool)
    write(out/'config.json',dict(entry=digest(__file__),feedback=digest(root/feedback),hints=digest(root/'hints.json'),
           initial=digest(root/'capture02/result/initial.jsonl'),source=source,learners=learners))
    print('eligible',len(pool),'of',len(learners),[(x['i'],x['reason']) for x in pool])

def stage(out,kind,pooldir,k,prior=''):
    out.mkdir();root=out.parent
    stage=out.name.removesuffix('_in');pool=root/pooldir
    assert kind in ['smoke','loop','end']
    choice=choose(read(pool/'pool.json'),k,4 if kind=='smoke' else 8)
    assert choice
    batches=lambda group:[group[z:z+4] for z in range(0,len(group),4)]
    groups={'live':batches(choice)}
    first=read(root/'pool01/pool.json')
    h=dict(stage=stage,kind=kind,parent=read(PRE/'fit01/result/live3_receipt.json')['sha'],lr=1e-5,
           initial=digest(root/'capture02/result/initial.jsonl'),learners=read(pool/'config.json')['learners'])
    if prior:
        rec=read(check(root/prior)/'live_receipt.json')
        h.update(prior=prior,state=rec['state'],steps=rec['count'],weight=rec['sha'])
    if kind=='end' and k==0:
        raise ValueError('control comparison needs a prior round')
    for name,x in groups.items():write(out/(name+'.json'),x)
    for f in ['train.jsonl','dev.jsonl']:shutil.copyfile(root/'panel01'/f,out/f)
    h.update(arms=list(groups),files={f.name:digest(f) for f in out.iterdir()})
    write(out/'manifest.json',h)
    print(stage,kind,[x['i'] for x in choice],sum(len(x['step']) for x in choice))
if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='pool':prepare(out,sys.argv[3],sys.argv[4])
    else:stage(out,sys.argv[2],sys.argv[3],int(sys.argv[4]),*sys.argv[5:])
