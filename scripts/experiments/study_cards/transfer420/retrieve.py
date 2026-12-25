"""Offline retrieval from question indexes, intersected with each student's strict prefix."""
import sys,re,json,hashlib,shutil,unicodedata
from pathlib import Path
from collections import defaultdict,Counter
from scripts.experiments.diagnoser_evidence.evidence import fields
BASE=Path('outputs/pa_opsd')
HOME=Path(__file__).resolve().parent
OUT=BASE/'transfer420_20261219_r1'
SOURCE=BASE/'gold_evidence_first/inputs_v1/sft_memory_first.jsonl'
P=BASE/'structure420_20261219_r1/release/teacher_only'
def read(p):
    with p.open(encoding='utf8') as f:return [json.loads(t) for t in f]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def lines(p,v):
    with p.open('x',encoding='utf8') as f:
        for x in v: print(json.dumps(x,ensure_ascii=False),file=f)
def norm(stem):
    t=unicodedata.normalize('NFKC',stem)
    t=re.sub(r'question_\d+-image_\d+','图',t)
    t=re.sub(r'\d+(?:\.\d+)?','#',t)
    return re.sub(r'[\s,。．.、:;()？?【】\u200d]','',t)
def strict(src,seq):
    x=src['messages'][1]['content']
    hist,cur=x.split('### INTERACTION HISTORY\n')[1].split('### CURRENT QUESTION\n')
    c=fields(cur.split('### MEMORY QUERIES')[0].strip())
    h=re.split(r'\n\n(?=\[\d+\]\n)',hist.strip())
    assert (src['sample_id'],c['qid'],c['date'].isoformat(),len(h),c['result'])==(seq['sample_id'],seq['current'],seq['cutoff'],199,'错误')
    old=defaultdict(list);cnt=Counter()
    for j,t in enumerate(h,1):
        v=fields(t)
        assert v['date']<=c['date'] and v['result'] in ('正确','错误')
        if v['date']==c['date']:cnt['tied']+=1;continue
        if v['qid']==c['qid']:cnt['repeat']+=1;continue
        old[v['qid']].append(dict(position=j,time=v['date'].isoformat(),correct=v['result']=='正确'))
    assert 199-cnt['tied']==seq['prior']
    return dict(row=seq['row'],sample_id=src['sample_id'],current=c['qid'],cutoff=seq['cutoff'],history=old,skipped=cnt)
def load():
    assert sha(SOURCE)=='dd01134a0c0b3065e37dec64027de975c0e77e71c63e5721ac70004fff346fbf'
    it={v['q']:v for v in read(P/'items.jsonl')}
    pairs={(v['old'],v['current']):v for v in read(P/'pairs.jsonl')}
    seq=read(P/'train420.jsonl')
    assert len(it)==5103 and len(seq)==420 and len(pairs)==591
    return it,pairs,seq
def build(dest):
    from sklearn.feature_extraction.text import TfidfVectorizer
    it,pairs,seq=load()
    h=[strict(a,b) for a,b in zip(read(SOURCE),seq,strict=True)]
    lines(dest/'prefix.jsonl',h)
    pool=defaultdict(set);cur=defaultdict(set)
    for x in h:
        cur[x['current']].update(x['history'])
        for a in x['history']:pool[a,x['current']].add(x['row'])
    assert len(pool)==40906 and set(pairs)<=pool.keys()
    keys=sorted(it,key=int);idx={k:i for i,k in enumerate(keys)}
    inv=defaultdict(set); norms={}
    for q,x in it.items():
        t=norm(x['stem']);norms[q]=t
        for kind,v in [('cluster',x['cluster']),('mask',t),*[('leaf',s) for s in x['leaves']],*[('path',s) for s in x['paths']]]:
            if v:inv[kind,v].add(q)
    mat=TfidfVectorizer(analyzer='char',ngram_range=(2,4),sublinear_tf=True).fit_transform([norms[k] for k in keys])
    # Sparse postings. No N-by-N pair matrix. Similarity affects recall only.
    hits=defaultdict(set);scores={}
    for b,u in cur.items():
        x=it[b]
        for name,v in [('cluster',x['cluster']),('mask',norms[b]),*[('leaf',s) for s in x['leaves']],*[('path',s) for s in x['paths']]]:
            for a in inv[name,v]&u:hits[a,b].add(name)
        col=(mat[idx[b]]@mat.T).tocoo()
        for j,z in zip(col.col,col.data,strict=True):
            a=keys[j]
            if a in u:
                scores[a,b]=round(float(z),6)
                if z>=0.16:hits[a,b].add('text')
    for x in h:
        b=x['current']
        for a in sorted(x['history'],key=lambda a:(-scores.get((a,b),0),int(a)))[:4]:
            if scores.get((a,b),0)>=.06:hits[a,b].add('near')
    for k in pairs:hits[k].add('legacy')
    rows=[dict(old=a,current=b,why=sorted(v),score=scores.get((a,b),0),rows=sorted(pool[a,b])) for (a,b),v in sorted(hits.items(),key=lambda r:tuple(map(int,r[0][::-1])))]
    lines(dest/'hits.jsonl',rows)
    d=dict(pool=len(pool),hits=len(hits),new=len(hits)-len(pairs),routes=Counter(z for t in hits.values() for z in t),skip=sum((x['skipped'] for x in h),Counter()),code=sha(Path(__file__)),input={str(t):sha(t) for t in [SOURCE,*sorted(P.glob('*.jsonl'))]},api=0)
    save(dest/'status.json',d);print(d['routes'],len(hits))
if __name__=='__main__':
    out=OUT/sys.argv[1];out.mkdir()
    shutil.copy2(__file__,out/'retrieve.py')
    build(out)
