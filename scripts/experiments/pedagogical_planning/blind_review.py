"""Append-only manual review of shuffled responses. Group keys are read only on reveal."""
from .common import *
def files(d):return sorted(d.glob('batch_*.jsonl'))
def parse(code):
    assert re.fullmatch('[AHN][MZEU]L?R?T?',code),code
    return dict(action=code[0],math=code[1],leak='L' in code,repeat='R' in code,trace='T' in code)
def collect(path):
    return [t for p in files(path) for t in rows(p)]
def verify(blind,book):
    source=F/blind/'samples.jsonl'
    data=rows(source);book=F/book
    assert load(book/'config.json')['source']==sha(source)
    assert load(book/'config.json')['plan']==sha(F/'逐稿核查约定.md')
    locked=collect(book)
    assert [m['number'] for m in locked]==list(range(len(locked)))
    for x,t in zip(data,locked):
        assert x['number']==t['number'] and t['item']==stamp(x) and len(t['basis'])>=2
        d=parse(t['code']);assert all(t[k]==v for k,v in d.items())
    return data,locked
def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def batch(blind,book,start,notes):
    # No key, no original payload, no API. A batch is written at most once.
    dest=F/book
    if start==0 and not dest.exists():
        dest.mkdir()
        write(dest/'config.json',dict(when=now(),blind=blind,source=sha(legacy(blind,'samples.jsonl')),
               reviewer='Codex',plan=sha(F/'逐稿核查约定.md'),api=0,updates=0))
        shutil.copyfile(__file__,dest/'blind_review.py')
        write(dest/'status.json',dict(status='running',start=now()))
    assert load(dest/'status.json')['status']=='running'
    data,locked=verify(blind,book)
    assert len(locked)==start and 1<=len(notes)<=30 and start+len(notes)<=len(data)
    add=[]
    for j,note in enumerate(notes,start):
        code,basis=note.split(' ',1)
        assert j==data[j]['number'] and len(basis.strip())>=2
        add.append(dict(number=j,item=stamp(data[j]),code=code,basis=basis,**parse(code)))
    dump(dest/('batch_%03d.jsonl'%start),add)
    print('recorded',start,'to',start+len(add)-1,'of',len(data))
def lock(out,blind,book,filename):
    assert filename in ('dev_codes01.txt','original_codes01.txt')
    data,locked=verify(blind,book)
    assert len(data)==len(locked)==(280 if filename=='dev_codes01.txt' else 140)
    dump(out/'samples.jsonl',locked)
    raw=''.join(v['action'] for v in locked)
    text(F/filename,raw+'\n')
    d=F/book
    rec=dict(source=blind,when=now(),review=book,n=len(data),files={p.name:sha(p) for p in files(d)},
         codes=sha(F/filename),plan=sha(F/'逐稿核查约定.md'),manifest=sha(out/'samples.jsonl'),api=0)
    write(out/'verified.json',rec)
    write(d/'final.json',dict(status='done',lock=out.name,**rec))
    (d/'final.json').replace(d/'status.json')
    print('locked',len(raw),rec['codes'])
def restore(out,folder,lockdir,reveal):
    cfg=load(pin(lockdir));labels=rows(pin(lockdir,'samples.jsonl'))
    src=F/cfg['source'];info=load(src/'config.json')
    assert info['source']==folder and info['stage']=='dev' and info['archive']==sha(F/folder/'return.tar')
    assert cfg['codes']==sha(F/'dev_codes01.txt')==load(legacy(reveal,'config.json'))['code']
    assert datetime.datetime.fromisoformat(cfg['when']).timestamp()<=legacy(reveal,'counts.json').stat().st_mtime
    assert len(labels)==cfg['n']==280
    people=frozen()
    data=rows(src/'samples.jsonl');key=rows(src/'key.jsonl')
    raw={k:rows(F/folder/'result'/('dev_'+k+'.jsonl')) for k in ('ask','hint')}
    paired=defaultdict(dict)
    for d,x,l in zip(data,key,labels,strict=True):
        assert stamp(d)==l['item'] and x['number']==d['number']==l['number']
        j=x['i'];k=x['arm'];msg=raw[k][j]
        assert msg['id']==x['id']==people[j]['id'] and msg['content']==x['original'] and d['text']==x['masked']
        assert x['original'].endswith(d['text'])
        paired[j][k]=l
    results=[]
    for j,t in enumerate(people):
        z=paired[j]
        results.append(dict(u=t['u'],q=t['q'],cluster=t['cluster'],strict=t['strict'],choice=t['choice'],
                index=j,pair=z['ask']['action']+z['hint']['action'],**z))
    assert len(paired)==len(results)==140
    agg={}
    for label,group in groups(results).items():
        m=Counter(t['pair'] for t in group)
        agg[label]=dict(n=len(group),joint=m,split=sum(t['pair']=='AH' for t in group),
             ask=Counter(t['ask']['action'] for t in group),hint=Counter(t['hint']['action'] for t in group))
    assert agg['all']['joint']==load(F/reveal/'counts.json')['joint']
    dump(out/'samples.jsonl',results)
    write(out/'verified.json',dict(folder=folder,lock=lockdir,n=140,blind_locked=True,api=0,splits=agg))
    print(agg['all'],agg['switch_total'],agg['switch_other'])
def old_blind(out):
    # Separate math audit of the historical deployment. No grading or scores.
    import secrets
    d=rows(C/'dev.jsonl');orig=model_data()
    order=list(range(140));secrets.SystemRandom().shuffle(order)
    dump(out/'samples.jsonl',[dict(number=j,question=d[i]['public'][1]['content'].split('知识点:')[0],text=orig[i]['content'])
           for j,i in enumerate(order)])
    write(out/'mapping.json',order)
    write(out/'verified.json',dict(n=140,api=0,source=sha(ORIGINAL/'generate/responses.jsonl')))
def run(out,mode,*args):
    {'lock':lock,'restore':restore,'old_blind':old_blind}[mode](out,*args)
