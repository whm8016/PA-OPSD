"""Single-reviewer assessment before looking up the condition. Read all, including screened out."""
from .common import *
from .binding import message_hash,bank
import secrets
CONTRACT=NEW/'正文复核补充.md'
def collect(inputs):
    by={}
    for stage in inputs:
        cfg=load(pin(stage,root=NEW))
        assert cfg['mode']=='speech' and cfg['checked'] and cfg['split']=='dev'
        for x in rows(pin(stage,'samples.jsonl',NEW)):
            item=dict(q=x['q'],stem=bank()[x['q']]['body'],text=x['math'])
            k=message_hash(item)
            z=by.setdefault(k,dict(item=item,rows=[]));assert z['item']==item
            z['rows'].append(dict(stage=stage,u=x['u'],condition=x['condition']))
    return by
def prepare(out,*inputs):
    by=collect(inputs)
    keys=list(by);secrets.SystemRandom().shuffle(keys)
    dump(out/'samples.jsonl',[dict(num=i,**by[k]['item']) for i,k in enumerate(keys)])
    write(out/'mapping.json',by)
    meta=dict(inputs=inputs,unique=len(keys),protocol=sha(CONTRACT),file=sha(__file__),rows=sum(len(t['rows']) for t in by.values()),api=0)
    write(out/'verified.json',meta);print('blind',meta['unique'],meta['rows'])
def parse(hidden,book):
    labels=[];b=NEW/book
    for line in read(b/'labels.txt').splitlines():
        if not line.strip():continue
        j,key,note=line.split(' ',2)
        assert int(j)==len(labels) and re.fullmatch('[AHN][MEZU][LRTQ]*',key) and note.strip(),line
        assert len(set(key[2:]))==len(key[2:])
        assert 'Q' not in key or key[0]=='N'
        labels.append(dict(j=int(j),stamp=message_hash(hidden[int(j)]),code=key,action=key[0],math=key[1],
            leak='L' in key,repeat='R' in key,trace='T' in key,clarify='Q' in key,note=note))
    assert len(labels)==len(hidden)
    return labels
def seal(out,blind,book):
    cfg=load(pin(blind,root=NEW));assert cfg['file']==sha(__file__) and cfg['protocol']==sha(CONTRACT)
    source=pin(blind,'samples.jsonl',NEW);labels=parse(rows(source),book)
    dump(out/'samples.jsonl',labels)
    write(out/'verified.json',dict(blind=blind,book=book,reviewer='Codex',api=0,labels=sha(NEW/book/'labels.txt'),
          source=sha(source),n=len(labels),file=sha(__file__)))
    print('sealed',len(labels))
def reveal(out,seal):
    lock=load(pin(seal,root=NEW));assert lock['file']==sha(__file__)
    blind=lock['blind'];cfg=load(pin(blind,root=NEW));by=collect(cfg['inputs'])
    assert load(pin(blind,'mapping.json',NEW))==by
    x=rows(pin(blind,'samples.jsonl',NEW));y=rows(pin(seal,'samples.jsonl',NEW))
    assert len(x)==len(y)==len(by)
    labels={}
    for t,z in zip(x,y,strict=True):
        assert t['num']==z['j'] and z['stamp']==message_hash(t)
        k=message_hash({i:t[i] for i in ('q','stem','text')})
        assert k in by and k not in labels;labels[k]=z
    samples=[]
    for stage in cfg['inputs']:
        for t in rows(pin(stage,'samples.jsonl',NEW)):
            k=message_hash(dict(q=t['q'],stem=bank()[t['q']]['body'],text=t['math']))
            samples.append(dict(stage=stage,**t,label=labels[k],body_hash=k))
    assert len(samples)==cfg['rows']
    dump(out/'samples.jsonl',samples)
    write(out/'verified.json',dict(lock=lock,sources=cfg['inputs'],rows=len(samples),unique=len(labels),api=0))
    print('revealed',len(samples),len(labels))
def run(out,mode,*args):{'prepare':prepare,'seal':seal,'reveal':reveal}[mode](out,*args)
