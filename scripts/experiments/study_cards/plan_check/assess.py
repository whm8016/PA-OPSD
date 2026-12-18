"""Link only locked decisions to prior receipts and labels. All intervals cluster by question."""
from collections import Counter
from .freeze import *
from ..lesson_rank.evaluate import bind
from ..harness.cross_scores import KEYS,stat,vector,exact

def summary(rows,values,null=None):
    if not len(rows):return None
    y=np.asarray(values,float)
    q,j=np.unique([r['qid'] for r in rows],return_inverse=True)
    n=len(q)
    totals=np.bincount(j,weights=y)
    size=np.bincount(j)
    w=np.random.default_rng(42).multinomial(n,[1/n]*n,size=10000)
    a=dict(n=len(rows),q=n,value=float(y.mean()),total=float(y.sum()),
           ci=np.quantile((w@totals)/(w@size),[.025,.975]).tolist())
    if null is not None:
        diff=(y-null)*4
        assert np.allclose(diff,np.rint(diff))
        a['null']=null
        a['flip_p']=exact(np.bincount(j,weights=np.rint(diff)).astype(int))
    return a

def group(rows,key):
    return {g:[z for z in rows if z[key]==g] for g in sorted(set(z[key] for z in rows))}|{'all':rows}

def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def sign(z):return float(np.sign(z))
def mark(v):return (sign(v)+1)/2

def edits(out,notes,f):
    h=check(f)
    assert h['analysis']==sha(Path(__file__).with_name('edits.py')) and h['edits']==sha(REV/'dev.jsonl')
    old=ROOT/'tutor_patch_20261216_r1/grade01/audited.jsonl'
    assert sha(old)=='931a0eb9b62dda7c55b8b5948585b5757dfcf77655cce34970e3747d41827d1d'
    allold=read(old)
    cache={(r['id'],r['content']):vector(r['score'])[4] for r in allold}
    assert len(allold)==114
    cases=[]
    for r,z in zip(read(f/'pairs.jsonl'),read(REV/'dev.jsonl'),strict=True):
        assert r['id']==z['id'] and r['qid']==z['q']
        score=[float(cache[z['id'],t]) for t in z['texts']]
        s=r['values']
        true=r['plan_index']
        assert h['questions'][true]==r['qid']
        gap=[mark(x) for j,x in enumerate(r['margin_all']) if j!=true]
        same_type=[mark(x) for j,x in enumerate(r['margin_all']) if j!=true and h['questions'][j] in notes]
        assert len(gap)==91 and len(same_type)==62
        metrics={k:mark(a[1]-a[2]) for k,a in s.items()}
        metrics.update(fix_original=mark(s['residual'][1]-s['residual'][0]),
                       placebo_mean=float(np.mean(gap)),placebo_noimage=float(np.mean(same_type)),
                       fix_content=score[1]-score[2],
                       true_minus_wrong=metrics['residual']-np.mean(gap),
                       true_minus_noimage=metrics['residual']-np.mean(same_type),
                       selected_minus_random=(metrics['residual']-.5)*(score[1]-score[2]))
        cases.append(dict(id=r['id'],qid=r['qid'],i=r['i'],metrics=metrics,
            grade=score,plan=notes[r['qid']]['label'],margin=s['residual'][1]-s['residual'][2]))
    write(out/'edits.jsonl',cases)
    nulls=dict(residual=.5,raw=.5,query=.5,wrong=.5,fix_original=.5,fix_content=0)
    return {k:{t:summary(g,[r['metrics'][t] for r in g],nulls.get(t)) for t in g[0]['metrics']} for k,g in group(cases,'plan').items()}

def math(rows,opt):
    assert rows
    def sums(g):
        data={}
        for k in opt:
            y=[r['labels'][r['use'][k]] for r in g]
            data[k]=dict(counts=dict(Counter(y)),error=summary(g,[t=='E' for t in y]),
               delta=summary(g,[int(t=='E')-int(r['labels'][r['use'][opt[0]]]=='E') for t,r in zip(y,g)],0))
        return data
    res={'all':sums(rows)}
    if len(rows)==86:
        z=[r for r in rows if set(r['labels'].values())=={'E','P'}]
        res['different']={k:sums(g) for k,g in group(z,'plan').items()}
    return res

def run(out):
    out.mkdir()
    f=BASE/'freeze01'
    e=BASE/'edits01'
    h=check(f)
    assert check(e)['freeze']==sha(f/'lock.json') and h['n']==140
    pub,plans=inputs()
    assert h['pack']==sha(PACK/'manifest.json') and h['notes']==sha(PLAN/'responses.jsonl')
    cache,receipts=bind(pub,load(PACK/'manifest.json'))
    notes=load(B/'final_math01/notes.json')
    for z in read(PLAN/'responses.jsonl'):
        if z['id'] in notes:assert digest(z['content'])==notes[z['id']]['hash']
    assert len(notes)==63
    labels={z['i']:z for z in load(B/'final_math01/labels.json')}
    panel=ROOT/'math_content_20261216_r1/panel01/responses.jsonl'
    known={}
    for z in read(panel):
        if z['arm'] not in NAMES:continue
        i=z['i']-1
        j=NAMES.index(z['arm'])
        assert pub[i]['id']==z['id'] and pub[i]['texts'][j]==z['text']
        known.setdefault(i,{})[j]=dict(error='E',unclear='U',no_explicit_error='N')[z['flag']]
    assert len(known)==36 and all(len(v)==6 for v in known.values())
    rows=[];a=[];b=[]
    for i,(r,v) in enumerate(zip(read(f/'choices.jsonl'),pub,strict=True)):
        assert r['id']==v['id'] and r['qid']==prepare(v)['qid'] and len(set(v['texts']))==6
        choices=dict(uniform=0,**r['choice'])
        pair=dict(joint314=2,sft314=3,**r['pair'])
        methods={k:NAMES[j] for k,j in choices.items()}|{k:k for k in NAMES}
        if i in labels:
            lab=labels[i]
            assert lab['q']==r['qid']
            tags={}
            for j,k in [(2,'oldjoint314'),(3,'oldsft314')]:
                m=lab['arms'][k]
                assert m['hash']==digest(v['texts'][j])
                tags[j]=m['label']
            b.append(dict(i=i+1,qid=r['qid'],plan=notes[r['qid']]['label'],labels=tags,use=pair))
        if i in known:a.append(dict(i=i+1,qid=r['qid'],labels=known[i],use=choices))
        rows.append(dict(i=i+1,id=r['id'],qid=r['qid'],source=methods,
             scores={k:c.get(r['id']) for k,c in cache.items()},noimage=i in labels))
    assert len(rows)==140 and len(b)==86 and len(a)==36
    write(out/'paired.jsonl',rows)
    write(out/'two.jsonl',b)
    write(out/'six.jsonl',a)
    stats=dict(keys=KEYS,receipts=receipts,arms={},contrasts={},edits=edits(out,notes,e),
        two=math(b,list(b[0]['use'])),six=math(a,list(a[0]['use'])))
    for k in rows[0]['source']:
        stats['arms'][k]=dict(**stat(rows,{k:1}),valid=sum(r['scores'][r['source'][k]] is not None for r in rows))
        if k=='residual':continue
        w=dict(residual=1);w[k]=-1
        comp=stat(rows,w)
        valid=[r for r in rows if all(r['scores'][r['source'][m]] is not None for m in w)]
        stats['contrasts'][k]=dict(full=comp,both=stat(valid,w),noimage=stat([r for r in rows if r['noimage']],w))
    save(out/'results.json',stats)
    lock(out,dict(stats=sha(Path(__file__)),selection=sha(f/'lock.json'),control=sha(e/'lock.json'),
        annotations={str(file):sha(file) for file in [B/'final_math01/notes.json',B/'final_math01/labels.json',panel]}))
    print(stats['edits']['all']['residual'],stats['contrasts']['uniform']['both']['wtl'])

if __name__=='__main__':run(BASE/sys.argv[1])
