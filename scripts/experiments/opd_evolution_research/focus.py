"""Evidence for the particular assertion in the generated draft. Same two clauses in both continuations."""
import csv
from .common import *
from .conditions import fill
from collections import Counter
PLAN='原稿错处核验约定.md'
TEMPLATES=('核对刚才这一步，应当说“{}”，应当排除“{}”。','核对刚才这一步，应当排除“{}”，应当说“{}”。')

def witnesses():
    # Fixed arithmetic witnesses, without executing input strings.
    assert {(14+i)+(10-i) for i in range(11)}=={24}
    assert 180/30==6 and 30*6==180 and 30/180!=6
    assert 6741%1000==741 and 741!=141 and 6741%8==741%8
    assert 15==11+4 and 15!=11-4
    # Fan from vertex zero of a convex n-gon. Consecutive vertices yield n-2 faces.
    assert all(len([(0,i,i+1) for i in range(1,n-1)])==n-2 for n in range(3,25))
    assert 12%2==12%3==0
    assert 90-55==35 and 75-35==40 and 55-40==15
    assert all(x*4+3*x==7*x for x in (1,2,-3)) and 4+3!=12
    assert (4*79+8)+79==415-4-8 and (4*79+8)-79!=415-4-8
    assert 3+2<6 and 3+2!=6
    assert 12+8+4==24 and 10+4==14 and 55*10==550 and 55/10!=550
    assert 80+10-6==84 and 3*4==12 and 3+4!=12
    x=2014//2-2
    assert (x+2)*2==2014 and (2014//2+2+2)*2!=2014
    assert all((x%5==0)==(x%10 in [0,5]) for x in range(1000))
    assert 17==4*4+1 and 17!=4*4-1
    assert 2*9+6==24 and (24-9)-9==6
    t=[117,81,83,19];s=[a+b for a,b in zip(t,t[1:])]
    assert s==[198,164,102] and 100 not in s
    assert (82+48)*4==520 and (82-48)*4!=520 and 15*5==75
    assert 9-1==8 and 5*15-65==10 and 5*12+5==65
    assert (70+55)*6-(70+55)*5==125 and 1+2==3
    assert 24+8==32 and 24==8*3 and 8*3!=8 and 2+3==5 and 2*3!=5
    return [0,1,2,3,4,5,6,7,8,9,10,11,12,14,15,16,17,18,19,20,21,22,23,24,27,29,30,31]
def readbank(path):
    t=list(csv.DictReader(path.read_text('utf8').splitlines(),delimiter='|'))
    assert [int(x['code']) for x in t]==witnesses() and len({x['q'] for x in t})==28
    assert all(x['true']!=x['false'] and x['true'] not in x['note'] and x['false'] not in x['note'] for x in t)
    return {x['q']:x for x in t}
def choices(entry,kind):
    a,b=entry['true'],entry['false']
    if kind:a,b=b,a
    v=TEMPLATES[kind]
    yes,no=[v.format(a,b),v.format(b,a)]
    assert Counter(yes)==Counter(no)
    y=[encode(yes),encode(no)]
    assert len(y[0])==len(y[1]) and all(decode(x)==z for x,z in zip(y,[yes,no]))
    rng=int(hashstr('focus1218/'+entry['q']+str(kind))[:5],16)%2
    return (y[::-1] if rng else y),rng
def run(out,parent,mode):
    assert mode in ('joint','base')
    src=read(use(parent,'info.json'))
    bank=DATA/'focus.psv';ref=readbank(bank)
    data={x['idx']:x for x in rows(use(src['facts'],'samples.jsonl'))}
    conf=read(use(src['source'],'verified.json'));assert conf['ok'] and conf['phase']=='first' and conf['seed']=='42'
    _,r,_,_=audit_gpu(conf['stage'])
    true={x['idx']:x for x in rows(r/'rollouts.jsonl') if x['arm']=='live'}
    assert len(true)==len(data)==32
    items=[];skip=[];meta=[];n=0
    for x in rows(use(parent,'tasks.jsonl')):
        i=x['idx'];z=data[i];y=true[i];p=x['prompts']
        assert len(x['cuts'])==2 and x['q']==y['q']==z['q']
        k=next(k for k in x['cuts'] if k!='empty');draft=x['cuts'][k]
        assert y['ended'] and y['tokens'][-1]==151645 and draft==y['tokens'][:-1] and decode(draft)==z['text']
        assert p['P']['ids']==y['prompt'] and p['M']['ids']==y['teacher']
        if k=='u':
            assert z['uncertain'] and z['q'] not in ref
            skip.append(z);continue
        assert k==('e' if z['error'] else 'p') and not z['uncertain']
        u=ref[z['q']];assert u['code']==z['code']
        s=fill(p['P']['messages'],u['note'],len(p['M']['ids']))
        g=p|{'S':dict(messages=s,ids=prompt(s))}
        assert len({len(g[a]['ids']) for a in 'NMS'})==1
        assert all(u[a] not in str(g) for a in ['true','false'])
        for kind in range(2):
            yy,bit=choices(u,kind)
            width=len(g['S']['ids'])+len(draft)+len(yy[0])
            assert width<4096
            n+=4*2*len(yy[0])
            j=i*2+kind
            items.append(dict(idx=j,q=z['q'],u=z['u'],prompts=g,cuts={k:draft},answers=yy,positive=bit))
            meta.append(dict(idx=j,real=i,kind=kind,q=z['q'],cluster=z['cluster'],k=k,statement=u,
                            n=len(yy[0]),draft=len(draft),width=width,draft_text=z['text'],step=y['step']))
    assert len(items)==56 and len(skip)==4 and Counter(x['k'] for x in meta)=={'p':40,'e':16}
    pilot=list(dict.fromkeys([max(meta,key=lambda x:x['width'])['idx']//2]+[
        max((x for x in meta if x['k']==k),key=lambda x:x['n'])['real'] for k in 'pe']))
    lead=[2*i+h for i in pilot for h in [0,1]]
    items.sort(key=lambda x:lead.index(x['idx']) if x['idx'] in lead else x['idx']+1000)
    lines(out/'samples.jsonl',meta);lines(out/'tasks.jsonl',items);lines(out/'uncertain.jsonl',skip)
    (out/'statements.psv').write_bytes(bank.read_bytes())
    flags=dict(origin=parent,panel=sha(use(parent,'tasks.jsonl')),teacher_mode=mode,pilot=lead,n=28,uncertain=4,positions=n,
          clauses=sha(bank),plan=sha(ROOT/PLAN),api=0,updates=0,
          conditions={'P':'public','N':'neutral','M':'original','S':'draft-specific'})
    write(out/'info.json',flags);print(flags)
