"""Separate audit for historical claims. Raw tutor drafts and Content outputs are read-only."""
from .common import *
from .events import bank,fetch,key,canonical
from .blind_review import stamp
from .judging_gate import expected
from . import blind_review
# p,m,r = explicit success, explicit mistake, reference without either claim.
# c = refers to the current question, x = notation (not a question id).
# u = no unique question number. Generic experience is not linked by guesswork.
ID=re.compile(r'[\[【［]\s*(?:第|题号[:：]?)?\s*([0-9]{1,6})\s*(?:题)?\s*[\]】］]|第\s*(\d{1,6})\s*题|题号[为是:：\s]*(\d{1,6})')
CUE=re.compile(r'以前|过去|回顾|还记得|记得你|之前|曾经|当时|那次|上次|以往|做过|做对过|答对过|类似的题|掌握|历史|原来你|也做对|那道题|那一题|解过|前面|先前|以前|这两题|用过|擅长|之前的题|之前那|以往|上道|上回')
def ids(s):
    return list(dict.fromkeys(next(x for x in m.groups() if x is not None) for m in ID.finditer(s)))
def assembly(tech,review,original):
    t=load(pin(tech));r=load(pin(review));o=load(pin(original))
    assert t['folder']==r['folder'] and r['blind_locked'] and t['passed']
    labels=rows(pin(review,'samples.jsonl'))
    oldbook=rows(pin(original,'samples.jsonl'))
    order=load(pin(o['source'],'mapping.json'))
    opaque=rows(pin(o['source'],'samples.jsonl'))
    jobs,links=expected(t['folder'])
    assert sorted(order)==list(range(140)) and len(opaque)==len(oldbook)==140
    for idx,i in enumerate(order):
        assert opaque[idx]['number']==oldbook[idx]['number']==idx
        assert opaque[idx]['text']==jobs[links[i]['arms']['original']-1]['content']
        assert oldbook[idx]['item']==stamp(opaque[idx])
        labels[i]['original']=oldbook[idx]
    lengths=rows(pin(tech,'samples.jsonl'))
    out=[]
    for i,(l,user,g) in enumerate(zip(links,frozen(),labels,strict=True)):
        assert l['id']==user['id'] and user['u']==g['u'] and user['q']==g['q'] and g['index']==i
        for k,a in enumerate(ARMS):
            ix=i+140*k
            v=lengths[ix];b=jobs[l['arms'][a]-1]
            assert v['u']==user['u'] and v['arm']==a and v['index']==i and b['id']==user['id']
            assert v['content_hash']==hashlib.sha256(b['content'].encode()).hexdigest()
            out.append(dict(u=user['u'],q=user['q'],index=i,arm=a,slot=l['arms'][a],
                 label=g[a],terminator=v['end'],n_tokens=v['n_out'],text=b['content']))
    return out
def prepare(out,tech,review,original):
    import secrets
    data=assembly(tech,review,original)
    assert len(data)==420
    seq=list(range(len(data)));secrets.SystemRandom().shuffle(seq)
    xs=[dict(number=n,text=data[j]['text'],ids=ids(data[j]['text']),cue=bool(CUE.search(data[j]['text'])),
           q=data[j]['q']) for n,j in enumerate(seq)]
    dump(out/'samples.jsonl',xs)
    write(out/'mapping.json',seq)
    meta=dict(tech=tech,review=review,original=original,n=len(xs),id=sum(bool(t['ids']) for t in xs),
         cue=sum(t['cue'] for t in xs),either=sum(bool(t['ids']) or t['cue'] for t in xs),api=0)
    write(out/'verified.json',meta);print(meta)
def annotation(x,code):
    assert code=='.' or re.fullmatch(r'(?:[pmrcx](?:\d+|u))(?:,[pmrcx](?:\d+|u))*',code),(x['number'],code)
    z=[] if code=='.' else [dict(q=c[1:],claim=c[0]) for c in code.split(',')]
    assert set(x['ids'])<={a['q'] for a in z},(x['number'],code,x['ids'])
    for item in z:
        q=item['q']
        if item['claim']=='c':assert q==x['q'],(x['number'],q,x['q'])
        if q!='u':assert q in x['text']
    return dict(number=x['number'],stamp=stamp(x),code=code,claims=z)
def batch(stage,book,start,values):
    path=F/book;source=pin(stage,'samples.jsonl')
    if start==0 and not path.exists():
        path.mkdir()
        write(path/'status.json',dict(status='running',started=now()))
        write(path/'config.json',dict(stage=stage,hash=sha(source),reviewer='Codex',api=0))
        shutil.copyfile(__file__,path/'historical.py')
    assert load(path/'status.json')['status']=='running' and load(path/'config.json')['hash']==sha(source)
    assert start==len(blind_review.collect(path)) and values
    data=rows(source)
    new=[annotation(data[j],c) for j,c in enumerate(values,start)]
    dump(path/('batch_%03d.jsonl'%start),new)
    print(start,'..',start+len(new)-1,'/',len(data))
def truth(t,item,past):
    q=item['q'];kind=item['claim']
    if kind in ('c','x'):return dict(**item,scope='current' if kind=='c' else 'notation')
    if q=='u':return dict(**item,scope='unspecified')
    personal=[canonical(e) for e in past if e['q']==q]
    visible=[c for c in t['card'] if c['q']==q]
    assert all(any(e['t']==a['t'] and e['y']==a['y'] for e in personal) for a in visible)
    y={'p':1,'m':0}.get(kind)
    newest=max((e['t'] for e in personal),default=None)
    def compare(g):
        s={e['y'] for e in g}
        if y is None:return 'reference'
        return 'unavailable' if not s else 'mixed' if len(s)>1 else 'verified' if y in s else 'conflict'
    return dict(**item,scope='card' if visible else 'personal_only' if personal else 'absent',
          card=visible,past=personal,expected=y,visible=compare(visible),ever=compare(personal),
          latest=compare([e for e in personal if e['t']==newest]),mixed=len({e['y'] for e in personal})>1)
def audit(out,stage,book):
    path=F/book;cfg=load(pin(stage));order=load(pin(stage,'mapping.json'))
    source=pin(stage,'samples.jsonl');assert load(path/'config.json')['hash']==sha(source)
    data=assembly(cfg['tech'],cfg['review'],cfg['original'])
    cases=rows(source);labels=blind_review.collect(path)
    assert len(data)==len(cases)==len(labels)==420 and sorted(order)==list(range(420))
    people=frozen()
    for x,label,j in zip(cases,labels,order,strict=True):
        a=data[j];assert x['text']==a['text'] and x['q']==a['q'] and label==annotation(x,label['code'])
        t=people[a['index']]
        p,ev=fetch(*key(t));assert p['u']==a['u']
        a['manual']=label;a['claims']=[truth(t,c,ev) for c in label['claims']]
    records=[]
    for i,t in enumerate(people):
        one={k:t[k] for k in ['u','q','strict','cluster','choice','image']}
        for a,v in zip(ARMS,data[3*i:3*i+3],strict=True):
            assert a==v['arm'] and t['u']==v['u']
            one[a]=v
        records.append(one)
    dump(out/'samples.jsonl',records)
    z={name:{k:summarize([x[assign(x,k)] for x in g]) for k in ALL} for name,g in groups(records).items()}
    write(out/'groups.json',z)
    write(out/'verified.json',dict(n=420,api=0,source=stage,book=book,files={p.name:sha(p) for p in blind_review.files(path)},all=z['all']))
    write(path/'end.json',dict(status='done',count=420,stage=out.name,time=now()))
    (path/'end.json').replace(path/'status.json')
    for k in ARMS:print(k,z['all'][k]['math'],z['all'][k]['scope'],z['all'][k]['visible'])
def summarize(g):
    claims=[c for a in g for c in a['claims']]
    numbered=[c for c in claims if c['scope'] in ('card','personal_only','absent')]
    direct=[c for c in numbered if c['claim'] in ('p','m')]
    return dict(n=len(g),math=Counter(a['label']['math'] for a in g),action=Counter(a['label']['action'] for a in g),
        cut=sum(not a['terminator'] for a in g),tokens=sum(a['n_tokens'] for a in g)/len(g),
        **{k:sum(a['label'][k] for a in g) for k in ('leak','trace','repeat')},
        history_rows=sum(any(c['scope'] not in ('notation','current') for c in a['claims']) for a in g),
        numbered_rows=sum(any(c['scope'] in ('card','personal_only','absent') for c in a['claims']) for a in g),
        conflict_rows=sum(any(c.get('visible')=='conflict' for c in a['claims']) for a in g),
        false_success_rows=sum(any(c.get('visible')=='conflict' and c['claim']=='p' for c in a['claims']) for a in g),
        scope=Counter(x['scope'] for x in claims),unspecified=Counter(x['claim'] for x in claims if x['scope']=='unspecified'),
        explicit=len(direct),mixed=sum(c['mixed'] for c in numbered),
        **{k:Counter(c[k] for c in direct) for k in ['visible','latest','ever']},
        success=Counter(c['visible'] for c in direct if c['claim']=='p'),
        mistake=Counter(c['visible'] for c in direct if c['claim']=='m'))
def run(out,mode,*args):{'prepare':prepare,'audit':audit}[mode](out,*args)
