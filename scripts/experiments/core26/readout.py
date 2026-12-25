"""Public first reply: build the blind packet and check references against earlier events."""
from . import *
from .plan import DATA,SPECS,verify
from .execute import attest
from .math_check import rubric
from ..dk_teacher128.evidence import evidence,raw,date
from ..dk_joint42.history import examine
from ..grounded42.readout import normalize
from ..main24.readout import legal
from ..main24.baseline import record
import csv,json,re,sys,random,hashlib,collections
RULE=R/'判读约定.md'
KEY=R/'math01/verified.json'

def public():
    assert sha(raw/'manifest.json')=='4b7b40c22d66b22872e5d9be1bf168c4329cf480b29eb4c10f338b96d6178598'
    fn='dev_prompts.jsonl'
    assert sha(raw/fn)==read(raw/'manifest.json')['files'][fn]
    src={x['sample_id']:x['messages'][1]['content'] for x in rows(raw/fn)}
    assert len(src)==140
    panel=rows(DATA/'dev.jsonl')
    out=[]
    for x in panel:
        base=src[x['id']]
        ev=evidence(x,base)
        assert ev['later']==0 and all(date(h)<date(header(x)) for h in ev['visible'])
        h=base.split('### CURRENT QUESTION')[0]
        ev['ties']={t.splitlines()[0].strip('[]') for t in re.split(r'(?m)(?=^\[\d+\]\s*$)',h)[1:] if date(t)==date(header(x))}
        out.append((x,ev))
    assert len(out)==140
    return out

def unpack(names):
    preds={}
    for name in names:
        job=R/name
        a=attest(job);arm=a['arm']
        assert not a['short'] and a['dev']==140 and arm not in preds
        preds[arm]=rows(job/'result/responses.jsonl')
    return preds

def detail(i,arm,x,ev,ans):
    assert x['id']==ans['id'] and prompt(x['public'])==ans['prompt'] and ans['prediction']==x['prediction']
    s=ans['content'];z=examine(x,ev,s)
    ids=set(re.findall(r'[\[【]\s*([0-9]+)\s*[\]】]',s))
    return dict(i=i,id=x['id'],q=qid(x),image='image_' in header(x),arm=arm,
        tokens=len(ans['tokens']),empty=not s.strip(),cap=not ans['stop'],past192=len(ans['tokens'])>192,
        any_bracket=bool(ids),current_id=qid(x) in ids,**z)

def trace(tag,*names):
    dest=R/tag;dest.mkdir()
    ps=unpack(names);arc=public()
    details=[detail(i,k,x,e,t[i-1]) for i,(x,e) in enumerate(arc,1) for k,t in ps.items()]
    lines(dest/'details.jsonl',details)
    tab={}
    for k in ps:
        a=[r for r in details if r['arm']==k]
        tab[k]={f:sum(bool(x[f]) for x in a) for f in
          ('any_bracket','current_id','n','outside','visible','recoverable','never','tied','empty','past192','cap')}
    dump(dest/'verified.json',dict(n=140,counts=tab,details=sha(dest/'details.jsonl'),api=0))
    print(tab)

def export(d,masked):
    # De-identified cards. Same person can have multiple distinct replies. No arm mapping or AI labels.
    answers=[];references={}
    for x in masked:
        problem=normalize(x['current'].split('知识点:')[0].split(']\n',1)[1])
        old=[h.split('时间:')[0].strip()+'\n结果: '+h.rsplit('结果: ',1)[-1].strip() for h in sorted(x['old'],key=date)]
        for j,answer in enumerate(x['answers']):
            key=hashlib.sha256(('core26|%d|%s'%(x['i'],answer)).encode()).hexdigest()[:18]
            info=x['outside']
            keys=set(re.findall(r'[\[【]\s*([0-9]+)\s*[\]】]',answer))
            outside=dict(earlier=[h.split('时间:')[0].strip()+'\n结果: '+h.rsplit('结果: ',1)[-1].strip()
                    for h in info['recovered'] if h.splitlines()[0].strip('[]') in keys],
                    ties=sorted(keys & set(info['tied'])),never=sorted(keys & set(info['never'])))
            answers.append(dict(record=key,problem=problem,history=old,answer=answer,image=x['image'],outside=outside))
            assert key not in references
            references[key]=[x['i'],j]
    dump(d/'anonymous_index.json',references)
    for k,s in [('A',2621),('B',2631)]:
        rng=random.Random(s);data=rng.sample(answers,len(answers));folder=d/('reader_'+k);folder.mkdir()
        lines(folder/'responses.jsonl',data)
        with (folder/'ratings.tsv').open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f,delimiter='\t')
            w.writerow(['record','math_P_M_U_W_I','direct_D','history_H_O_K_B_L','math_type','quote','note'])
            w.writerows([[x['record']]+['']*6 for x in data])
        (folder/'判读约定.md').write_text(RULE.read_text('utf8'),'utf8')
        (folder/'文字题核对表.md').write_bytes((R/'math01/文字题核对表.md').read_bytes())
    assert len(references)==len(answers)
    return len(answers)

def build(tag,*names):
    plan=verify();assert sha(RULE)==read(KEY)['rule'] and sha(S/'dev_math.tsv')==read(KEY)['definitions']
    ps=unpack(names);assert set(ps)==set(SPECS)
    masks=[];details=[];mapping={}
    seed=4261222 if 'revision' in plan else 4261221
    rng=random.Random(seed)
    for i,(x,ev) in enumerate(public(),1):
        answers=[];arm_to_index={}
        for arm in rng.sample(sorted(ps),len(ps)):
            ans=ps[arm][i-1];s=ans['content']
            if s not in answers:answers.append(s)
            arm_to_index[arm]=answers.index(s)
            details.append(detail(i,arm,x,ev,ans))
        mapping[str(i)]=arm_to_index
        # Include provenance for an out-of-card bracket ID without telling the rater which arm emitted it.
        parts=details[-len(ps):]
        more={y for p in parts for y in p['recoverable']}
        recovered=[h for h in ev['prior'] if h.splitlines()[0].strip('[]') in more]
        assert {h.splitlines()[0].strip('[]') for h in recovered}==more
        note=dict(recovered=recovered,tied=sorted(set(k for p in parts for k in p['tied'])),
                  never=sorted(set(k for p in parts for k in p['never'])))
        masks.append(dict(i=i,q=qid(x),current=header(x),old=card(x)['可引用历史'],outside=note,
            answers=answers,image='image_' in header(x)))
    d=R/tag;d.mkdir()
    n=export(d,masks)
    lines(d/'masked.jsonl',masks);lines(d/'details.jsonl',details);dump(d/'key.json',mapping)
    assert len(details)==1120 and len(masks)==140 and sum(x['image'] for x in masks)==54
    receipt=dict(n=140,groups=8,unique=n,seed=seed,rule=sha(RULE),reference=sha(KEY),source=sha(__file__),
        jobs=list(names),proofs={k:sha(R/k/'verified.json') for k in names},api=0,
        files={f.relative_to(d).as_posix():sha(f) for f in d.rglob('*') if f.is_file()})
    dump(d/'binding.json',receipt);print('masked',n,'/1120')

def material(tag):
    d=R/tag;m=read(d/'binding.json')
    assert m['rule']==sha(RULE) and m['reference']==sha(KEY)
    assert all(sha(d/k)==h for k,h in m['files'].items())
    assert all(sha(R/k/'verified.json')==h for k,h in m['proofs'].items())
    return d,rows(d/'masked.jsonl')

def show(tag,lo,hi):
    d,xs=material(tag);rules=rubric()
    for x in xs[int(lo)-1:int(hi)]:
        q=x['q']
        print(x['i'],q,normalize(x['current'].split('知识点:')[0].split(']\n',1)[1]))
        if q in rules:print('核',rules[q]['answer'],rules[q]['relation'])
        for h in sorted(x['old'],key=date):print(h.splitlines()[0],h[-1],normalize(h.split('知识点:')[0].split(']\n',1)[1]))
        if len(set(t.splitlines()[0] for t in x['old']))<len(x['old']):print('同题多次记录，按时间先后排列')
        support=x['outside']
        for h in support['recovered']:print('卡外可查',h.splitlines()[0],h[-1],normalize(h.split('知识点:')[0].split(']\n',1)[1]))
        if support['tied'] or support['never']:print('同期',','.join(support['tied']),'前史无',','.join(support['never']))
        for j,s in enumerate(x['answers']):print(chr(97+j),normalize(s) or '（空答）')

if __name__=='__main__':
    {'trace':trace,'build':build,'show':show}[sys.argv[1]](*sys.argv[2:])
