"""Audit branch stability across already executed 7B parameter updates."""
from .source import *
from itertools import product
def status(x):return 'bad' if x['code'] in ('A','AM','M') else x['code']
def common(a,b):
    return next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
def best(t,rs,tok):
    out=[]
    for p,n in product(rs,repeat=2):
        if status(p)!='ok' or status(n)!='bad' or not p['first'] or p['first']!=n['first']:continue
        a,b=p['tokens'],n['tokens']
        j=common(a,b)
        if j>=min(len(a),len(b)):continue
        _,end,pre=bounds(tok,dict(content=p['text'],tokens=a),p['first'])
        if j<end:continue
        out.append(dict(i=t['i'],q=t['current'],j=j,pos=p['arm'],neg=n['arm'],p=p['key'],n=n['key'],after=j-end,
            prefix=a[:j],win=a[j],lose=b[j],error=n['code']))
    if not out:return None
    return max(out,key=lambda x:(x['j'],HIST.index(x['pos']),HIST.index(x['neg'])))
def classify(v,p):
    if not p:return 'none'
    if v['tokens'][:p['j']]!=p['prefix'] or len(v['tokens'])<=p['j']:return 'earlier'
    z=v['tokens'][p['j']]
    return 'win' if z==p['win'] else 'lose' if z==p['lose'] else 'other'
def run(out):
    out.mkdir()
    src=out.parent/'source01'
    for f,h in read(src/'config.json')['files'].items():assert digest(src/f)==h
    tok=Tokenizer.from_file(str(TOK))
    people=rows(src/'people.jsonl')
    prior=read(src/'prior.json')
    marks={}
    for x,line in zip(rows(src/'blind.jsonl'),(out.parent/'核对.txt').read_text('utf8').splitlines(),strict=True):
        j,c,note=line.split(' ',2)
        assert x['j']==int(j) and c in ['A','M','AM','ok','unclear'] and note
        assert x['key'] not in prior and x['key'] not in marks
        marks[x['key']]=[c,note]
    by=defaultdict(dict)
    for r in rows(src/'raw.jsonl'):
        i=r['i'];assert key(i,r['text'])==r['key']
        label,note=(prior|marks)[r['key']]
        v=dict(**r,code=label,note=note)
        by[i][r['arm']]=v
        add(out/'labeled.jsonl',v)
    forks={};testing=[]
    for t in people:
        i=t['i'];r=by[i]
        assert list(r)==list(HIST+TEST)
        pair=best(t,[r[n] for n in HIST],tok)
        if pair:
            forks[i]=pair
            add(out/'pairs.jsonl',pair)
        for n in TEST:
            v=r[n]
            rec=dict(i=i,arm=n,q=t['current'],side=classify(v,pair),actual=status(v),new=v['key'] not in prior,key=v['key'])
            testing.append(rec)
            add(out/'holdout.jsonl',rec)
    summary={}
    for name,group in [('all',testing),('novel',[x for x in testing if x['new']]),('dedup_novel',list({x['key']:x for x in testing if x['new']}.values()))]:
        sides={k:Counter(x['actual'] for x in group if x['side']==k) for k in ('none','earlier','other','win','lose')}
        both=[i for i in forks if {'win','lose'}<={x['side'] for x in group if x['i']==i}]
        summary[name]=dict(n=len(group),sides=sides,both=both)
        print(name,len(group),sides,both)
    changes=[];lesson=[]
    for k,arm in enumerate(HIST[:3]):
        groups=read(PRE/f'phase0{k+1}_in/live.json')
        xs=sum(groups,[])
        for t in people:
            i=t['i'];a=by[i][arm];c=by[i][HIST[k+1]]
            own=[x for x in xs if x['i']==i]
            role='own' if own else 'peer' if any(x['current']==t['current'] for x in xs) else 'other'
            entry=dict(i=i,q=t['current'],stage=k+1,role=role,before=status(a),after=status(c),a=a['key'],b=c['key'])
            if own:
                assert len(own)==1 and status(a)=='bad'
                x=own[0]
                assert a['tokens'][:len(x['prefix'])]==x['prefix'] and x['prompt']==t['prompt']
                entry.update(already=x['hint'].strip() in a['text'],later=x['hint'].strip() in c['text'],
                     matches_first=x['step'][0]==a['tokens'][len(x['prefix'])],
                     directly_emitted=c['tokens'][:len(x['prefix'])+len(x['step'])]==x['prefix']+x['step'])
                lesson.append(entry)
            changes.append(entry);add(out/'updates.jsonl',entry)
    moves={k:Counter(x['before']+'_'+x['after'] for x in changes if x['role']==k) for k in ('own','peer','other')}
    targets={k:sum(x[k] for x in lesson) for k in ('already','later','matches_first','directly_emitted')}
    assert len(changes)==102 and len(lesson)==24
    print('eligible',len(forks),'moves',moves,'target',targets)
    write(out/'summary.json',dict(pair_count=len(forks),arms=summary,moves=moves,targets=targets,entry=digest(__file__),marks=digest(out.parent/'核对.txt')))
if __name__=='__main__':run(Path(sys.argv[1]))
