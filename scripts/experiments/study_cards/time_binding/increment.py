"""Score each new text at most once on the local frozen CPU reader."""
from .free_read import *
from .full_audit import summarize_reply
from .compare import ARMS
from ..harness import cross_analysis as ca
from ..lesson_rank.pack import FOLDERS
import json
def prepare(out,arm):
    assert arm in ['fixed','mixed']
    out.mkdir()
    dest=out/'pack01';dest.mkdir()
    if arm=='fixed':
        o=BASE/'snapshot01'
        assert verify(o)['stage']=='full01'
    else:
        o=BASE/'full01/result'
        assert load(BASE/'audit_full01/verified.json')['done']==sha(o/'done.json')
        assert all(sha(o/f)==key for f,key in verify(BASE/'snapshot01')['hashes'].items())
        verify(o)
    assert verify(LOCK/'freeze01') and verify(DUAL/'pack01')
    old=read(LOCK/'freeze01/choices.jsonl');full=read(DUAL/'pack01/all.jsonl')
    anchor=read(DUAL/'pack01/drafts.jsonl')[0]
    data=[dict(anchor,j=-1)];rows=[];local=[]
    cards=read(BASE/'full_panel01/dev.jsonl')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    base=ca.load(BASE.parent/'harness_cross_20261216_r1',['A'])
    fixed=read(BASE/'snapshot01/fixed_dev.jsonl')
    replies=read(o/(arm+'_dev.jsonl'))
    assert len(replies)==140
    for x,y,r,c,b,prev in zip(old,full,replies,cards,base,fixed,strict=True):
        assert x['id']==y['id']==r['id']==b['id']==prev['id'] and y['prompt']==r['prompt']==prev['prompt']
        assert x['image']==y['blind'] and x['h'][0]==digest(y['texts'][0])
        v=summarize_reply(c,r,tok)
        matched=bool(ca.mentioned(v['text'])&set(b['refs'])&set(b['A']['visible']))
        local.append(dict(id=r['id'],q=c['q'],matched=matched,**v))
        if y['blind']:continue
        text=r['content'];h=digest(text)
        entry=dict(j=x['j'],id=x['id'],q=x['qid'],parent=x['math'][0],parent_hash=x['h'][0],reply=h)
        assert text.strip() and x['j']==y['j']
        if h!=entry['parent_hash'] and (arm=='fixed' or h!=digest(prev['content'])):
            data.append(dict(j=y['j'],i=ARMS.index(arm),text=text,digest=h,question=y['question']))
        rows.append(entry)
    assert len(rows)==86 and len({x['q'] for x in rows})==63
    write(out/'inspected.jsonl',local)
    write(dest/'all.jsonl',rows);write(dest/'drafts.jsonl',data)
    shutil.copyfile(BASE/'全文预案.md',out/'预案.md')
    save(dest/'done.json',dict(n=len(data),hashes={p.name:sha(p) for p in dest.iterdir()},plan=sha(out/'预案.md'),
        source=sha(o/'done.json'),base=sha(LOCK/'freeze01/done.json'),code=sha(Path(__file__)),arm=arm,observed=sha(out/'inspected.jsonl')))
    print(arm,len(data),{k:sum(x[k] for x in local) for k in ('matched','hit','clean','safe','silent','outside','cap','eos','n')})

def compare_both(out,folders):
    out.mkdir()
    values={};res=[];keys=[];sources=[]
    for a,f in zip(ARMS[1:],folders,strict=True):
        src=BASE/f
        info=verify(src/'pack01');n=verify(src/'math01')
        assert info['arm']==a and info['n']==n['n'] and info['code']==sha(Path(__file__))
        cfg=load(src/'math01/config.json');keys.append(cfg['key'])
        assert cfg['data']==sha(src/'pack01/done.json') and cfg['updates']==cfg['api']==0
        sources.append(sha(src/'math01/done.json'))
        for z,v in zip(read(src/'pack01/drafts.jsonl'),read(src/'math01/rows.jsonl'),strict=True):
            assert (z['j'],z['i'],digest(z['text']))==(v['j'],v['i'],v['digest']) and z['digest']==v['digest']
            assert values.setdefault((z['j'],z['digest']),v['value'])==v['value']
        res.append(read(src/'pack01/all.jsonl'))
    assert keys[0]==keys[1]==load(PREV/'free01/math01/config.json')['key']
    rows=[]
    for x,y in zip(*res,strict=True):
        assert all(x[k]==y[k] for k in ('id','j','q','parent','parent_hash'))
        values[x['j'],x['parent_hash']]=x['parent']
        rows.append(dict(id=x['id'],j=x['j'],q=x['q'],parent=x['parent'],fixed=values[x['j'],x['reply']],mixed=values[y['j'],y['reply']]))
    write(out/'paired.jsonl',rows)
    summary={a+'_'+b:stats([x[a]-x[b] for x in rows],[x['q'] for x in rows]) for a,b in [('mixed','fixed'),('mixed','parent'),('fixed','parent')]}
    save(out/'results.json',summary);print(summary)
    save(out/'done.json',dict(api=0,key=keys[0],sources=sources,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    if sys.argv[2]=='compare':compare_both(BASE/sys.argv[1],sys.argv[3:])
    else:prepare(BASE/sys.argv[1],sys.argv[2])
