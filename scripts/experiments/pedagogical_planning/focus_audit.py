"""What changes after removing the three generic greetings? Always run on static, verified items."""
from .common import *
from .events import bank,key
from .step_writer import INTRO
from .step_arithmetic import solve
from .panels import encode
from .structure import inspect_math
from . import fresh
import math
PLAN_FOCUS=NEW/'数学起点复核约定.md'

def strip_intro(s):
    for t in INTRO.values():
        s=s.removeprefix(t)
    return s

def numbers(body):
    return [int(v) for v in re.findall(r'\d+',body)]

def check_printed(x,m,text):
    # Verify every digit in the new O/C texts. Separate from the human review of what the digits mean.
    p=x['plan'];q=x['q'];s=solve(m);d=s['givens'];a=s['solution']
    supplied=set(numbers(bank()[q]['body']))
    assert set(numbers(text))<=supplied,(q,p,text)
    if p[0]=='A':
        assert '＝' not in text and '。' not in text
        return 'ask'
    assert '。' in text and p[0]=='H'
    head=text.rsplit('。',1)[0]
    if p[1]=='O':
        assert '□' in head
        if m['op']=='F':
            assert numbers(head)==[d[k] for k in 'nkr']
            assert divmod(d['n'],a['d'])==(d['k'],d['r'])
        elif '＋' in head or '－' in head:
            val=a[m['sought'][0]['expression'][0]]
            (c,)=numbers(head)
            assert val+(c if '＋' in head else -c)==s['answers'][0]
        else:assert not numbers(head)
        return 'target'
    assert p[1]=='C'
    values=numbers(head)
    if m['op']=='F':
        assert values==[d['r'],d['n'],d['r']] and values[1]-values[2]==a['d']*d['k']
    elif m['op']=='A':
        prod=math.prod(values)
        assert len(values) in (1,2) and prod==abs(d['r']) and ('少' in head)==(d['r']<0)
        assert a['t']==a['n']*d['a']+(-prod if '少' in head else prod)
    elif m['op']=='G':
        assert values==[d['a'],d['c']] and a['b']-values[0]==a['l']-a['b']==values[1]-a['l']
    elif m['op']=='S':
        if m['conversion']=='带余':
            if len(values)==4:assert values[0]==values[1] and values[1]-values[2]-values[3]==a['l']+a['b']
            else:assert values==[a['l']+a['b']]*2
        elif '变化后的总数' in head:
            first,*rest=[int(i) for i in re.findall(r'[+-]?\d+',head.replace('＋','+').replace('－','-'))]
            assert first+sum(rest)==a['l']+a['b']
        else:assert values==[a['l']+a['b']]
    elif m['op']=='D':
        if m['conversion']=='直接':assert values==[a['l']-a['b']]
        else:
            assert len(values)==4 and len(set(values))==1
            if '缩小' in head:
                assert a['l']-a['b']-sum(values[-2:])==(10 if q=='1106' else 0)
            else:assert sum(values[-2:])==a['l']-a['b']
    else:raise ValueError(q)
    return 'condition'

def run(out,release,base):
    old=load(pin(base,root=NEW));v=load(pin(release,root=NEW))
    assert v['release']==old['release']==fresh.DIGEST
    assert all(sha(HERE/(k+'.py'))==old['files']['longtutor_planning/'+k+'.py'] for k in ('compose_live','step_writer','release_binding','step_arithmetic'))
    # The reviewed identities live in the immutable delivery. Add just the proposed writer to that package.
    base_dir=NEW/base/'delivery'
    assert sha(base_dir/'manifest.json')==old['sha']
    assert all(sha(base_dir/f)==h for f,h in old['files'].items())
    sys.path.insert(0,str(base_dir))
    import longtutor_planning as module
    assert Path(module.__file__).resolve()==base_dir/'longtutor_planning/__init__.py'
    module.__path__.append(str(out/'code'))
    from longtutor_planning.focus_writer import FocusHarness
    Harness=module.Harness
    subjects={x['q']:x for x in rows(pin(v['source'],'samples.jsonl',NEW)) if x['covered'] and x['split'] in ('train','dev')}
    original=Harness(fresh.HOME);after=FocusHarness(fresh.HOME)
    texts=rows(pin(v['library'],'samples.jsonl',NEW))
    record={};results=[];kinds=Counter()
    byq={t['q'] for t in texts};assert len(byq)==20
    for q in sorted(byq,key=int):
        t=subjects[q];args=(*key(t),bank()[q]['body'])
        old_req=original.prepare(*args);req=after.prepare(*args)
        assert old_req==req and req.reason=='verified'
        m=after._store.get_item(q)['math']
        inspect_math(q,m)
        for x in texts:
            if x['q']!=q:continue
            p=x['plan']
            a=original.respond(*args,old_req.receipt,p);b=after.respond(*args,req.receipt,p)
            assert a['status']==b['status']=='ready' and not b['reference'] and not b['relation'],(q,p,a,b)
            assert a['shown']==a['body']==x['wording'] and b['shown']==b['body']
            body=b['body'];assert body.count('？')==1
            assert len(encode(body))<96 and b['screen']=='keep'
            if p[0]=='U' or p[1]=='L':
                assert a==b
                kind='preserved'
            else:
                assert strip_intro(body)!=strip_intro(a['body']) and not b['verified_age']
                kind=check_printed(x,m,body)
            kinds[kind]+=1
            results.append(dict(q=q,plan=p,split=x['split'],prior=a['body'],body=body,check=kind,n=len(encode(body))))
            record[q,p]=a['body'],body
    assert len(record)==len(results)==540
    changes={}
    for h in 'AHU':
        variants=Counter()
        for q in byq:
            for f in 'SFW':
                sizes=tuple(len({strip_intro(record[q,h+o+'XN'+f][i]) for o in 'OCL'}) for i in [0,1])
                variants[str(sizes)]+=1
        changes[h]=dict(variants)
    dump(out/'samples.jsonl',results)
    summary=dict(questions=len(byq),plans=len(results),comparisons=changes,checks=kinds,max_tokens=max(x['n'] for x in results),
        source=release,base=base,protocol=sha(PLAN_FOCUS),writer=sha(HERE/'focus_writer.py'),api=0,updates=0)
    write(out/'verified.json',summary)
    print(summary)
