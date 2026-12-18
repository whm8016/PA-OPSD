"""Mechanistic readout on unselected full free replies, restricted to the 86 text-only cases."""
from .pack import *
from ..math_weight.mechanism import stats
from ..math_weight.pack import verify,digest,PREV as DUAL
from ..dual_read.freeze import BASE as LOCK
import shutil
def pack(out,fit,audit):
    out.mkdir()
    dest=out/'pack01';dest.mkdir()
    assert fit.startswith('full') and load(BASE/audit/'verified.json')['stage']==fit
    o=BASE/fit/'result';verify(o)
    assert verify(LOCK/'freeze01') and verify(DUAL/'pack01')
    old=read(LOCK/'freeze01/choices.jsonl');full=read(DUAL/'pack01/all.jsonl')
    anchor=read(DUAL/'pack01/drafts.jsonl')[0]
    a,b=[read(o/(k+'_dev.jsonl')) for k in ('fixed','mixed')]
    data=[dict(anchor,j=-1)]
    rows=[]
    for x,y,t,u in zip(old,full,a,b,strict=True):
        assert x['id']==y['id']==t['id']==u['id'] and y['prompt']==t['prompt']==u['prompt']
        assert x['image']==y['blind'] and x['h'][0]==digest(y['texts'][0])
        if y['blind']:continue
        entry=dict(j=x['j'],id=x['id'],q=x['qid'],parent=x['mixed'][0],hashes=[x['h'][0]])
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
        fit=sha(o/'done.json'),base=sha(LOCK/'freeze01/done.json'),code=sha(Path(__file__))))
    print('to measure',len(data))
def compare(out,folder,run):
    out.mkdir()
    src=BASE/folder
    info=verify(src/'pack01');n=verify(src/run)
    assert n['n']==info['n'] and load(src/run/'config.json')['data']==sha(src/'pack01/done.json')
    values={}
    for z,v in zip(read(src/'pack01/drafts.jsonl'),read(src/run/'rows.jsonl'),strict=True):
        assert z['j']==v['j'] and z['i']==v['i'] and digest(z['text'])==z['digest']==v['digest']
        values[z['j'],z['digest']]=v['value']
    rows=read(src/'pack01/all.jsonl')
    for t in rows:
        values[t['j'],t['hashes'][0]]=t['parent']
        t['fixed'],t['mixed']=[values[t['j'],k] for k in t['hashes'][1:]]
    write(out/'paired.jsonl',rows)
    res={a+'_'+b:stats([x[a]-x[b] for x in rows],[x['q'] for x in rows]) for a,b in [('mixed','fixed'),('mixed','parent'),('fixed','parent')]}
    save(out/'results.json',res)
    print(res)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='pack':pack(BASE/sys.argv[2],*sys.argv[3:])
    else:compare(BASE/sys.argv[1],*sys.argv[2:])
