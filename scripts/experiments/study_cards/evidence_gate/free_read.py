"""Mechanistic readout on unselected full free replies, restricted to the 86 text-only cases."""
from .panel import *
from ..math_weight.mechanism import stats
from ..math_weight.pack import verify,digest,PREV as DUAL
from ..dual_read.freeze import BASE as LOCK
import shutil
def pack(out,fit,audit):
    out.mkdir()
    dest=out/'pack01';dest.mkdir()
    assert fit.startswith('full')
    if audit=='snapshot01':
        o=BASE/audit
        assert verify(o)['stage']==fit and load(o/'config.json')['input']==sha(BASE/'full_panel01/manifest.json')
    else:
        assert load(BASE/audit/'verified.json')['stage']==fit
        o=BASE/fit/'result';verify(o)
        assert load(BASE/audit/'verified.json')['done']==sha(o/'done.json')
    assert verify(LOCK/'freeze01') and verify(DUAL/'pack01')
    old=read(LOCK/'freeze01/choices.jsonl');full=read(DUAL/'pack01/all.jsonl')
    anchor=read(DUAL/'pack01/drafts.jsonl')[0]
    a,b=[read(o/(k+'_dev.jsonl')) for k in ('plain','paired')]
    data=[dict(anchor,j=-1)]
    rows=[]
    for x,y,t,u in zip(old,full,a,b,strict=True):
        assert x['id']==y['id']==t['id']==u['id'] and y['prompt']==t['prompt']==u['prompt']
        assert x['image']==y['blind'] and x['h'][0]==digest(y['texts'][0])
        if y['blind']:continue
        entry=dict(j=x['j'],id=x['id'],q=x['qid'],parent=x['math'][0],hashes=[x['h'][0]])
        assert x['j']==y['j']
        for side,r in enumerate((t,u),1):
            text=r['content'];h=digest(text)
            assert text.strip()
            if h not in entry['hashes']:data.append(dict(j=y['j'],i=side,text=text,digest=h,question=y['question']))
            entry['hashes'].append(h)
        rows.append(entry)
    assert len(rows)==86 and len({x['q'] for x in rows})==63
    write(dest/'all.jsonl',rows);write(dest/'drafts.jsonl',data)
    shutil.copyfile(BASE/'全文预案.md',out/'预案.md')
    save(dest/'done.json',dict(n=len(data),hashes={p.name:sha(p) for p in dest.iterdir()},plan=sha(out/'预案.md'),
        fit=sha(o/'done.json'),stage=fit,audit=audit,base=sha(LOCK/'freeze01/done.json'),code=sha(Path(__file__))))
    print('to measure',len(data))
def compare(out,folder,run):
    out.mkdir()
    src=BASE/folder
    info=verify(src/'pack01');n=verify(src/run)
    full=BASE/info['stage']/'result'
    assert verify(full)['updates']==0 and sha(full/'done.json')==load(BASE/'audit_full01/verified.json')['done']
    if info['audit']=='snapshot01':
        assert info['fit']==sha(BASE/'snapshot01/done.json')
        assert all(sha(full/k)==v for k,v in verify(BASE/'snapshot01')['hashes'].items())
    assert n['n']==info['n'] and load(src/run/'config.json')['data']==sha(src/'pack01/done.json')
    values={}
    for z,v in zip(read(src/'pack01/drafts.jsonl'),read(src/run/'rows.jsonl'),strict=True):
        assert z['j']==v['j'] and z['i']==v['i'] and digest(z['text'])==z['digest']==v['digest']
        values[z['j'],z['digest']]=v['value']
    rows=read(src/'pack01/all.jsonl')
    for t in rows:
        values[t['j'],t['hashes'][0]]=t['parent']
        t['plain'],t['paired']=[values[t['j'],k] for k in t['hashes'][1:]]
    cfg=load(src/run/'config.json')
    assert cfg['api']==cfg['updates']==0 and cfg['key']==load(TB/'fixed_read01/math01/config.json')['key']
    for x,y in zip(rows,read(TB/'full_math01/paired.jsonl'),strict=True):
        assert x['id']==y['id'] and x['parent']==y['parent']
        x['fixed']=y['fixed']
    write(out/'paired.jsonl',rows)
    res={a+'_'+b:stats([x[a]-x[b] for x in rows],[x['q'] for x in rows]) for a,b in [('paired','plain'),('paired','parent'),('plain','parent'),('paired','fixed')]}
    save(out/'results.json',res)
    save(out/'done.json',dict(api=0,key=cfg['key'],source=sha(src/run/'done.json'),code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(res)
if __name__=='__main__':
    assert __debug__
    if sys.argv[2]=='pack':pack(BASE/sys.argv[1],*sys.argv[3:])
    else:compare(BASE/sys.argv[1],*sys.argv[2:])
