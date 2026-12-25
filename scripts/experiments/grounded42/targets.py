"""Compile independently reviewed first turns and freeze changed-variable manifests."""
import collections,re,sys
from . import (R,SRC,J,ARMS,inputs,read,rows,lines,dump,sha,qid,card,header,fixture)
from .teach import T,build
from ..tutor_harness20.design import ids,encode

def tsv(path):
    f={}
    for l in path.read_text('utf8').splitlines():
        k,*values=l.split('\t')
        assert len(values)==3 and k not in f and all(v.strip() for v in values)
        f[k]=values
    return f

def guides():
    table=tsv(SRC/'relations.tsv')
    assert set(table)==set(map(qid,inputs()[1])) and len(table)==57
    return table

def reviews():
    data={}
    for f in sorted(SRC.glob('review*.tsv')):
        block=tsv(f);assert not set(data)&set(block)
        data.update(block)
    return {int(k):v for k,v in data.items()}

def transform(i,x,review,guide):
    action,reason,repl=review
    f=T/f'{i-1:03d}.json'
    assert f.with_suffix('.claim').exists()
    if f.exists():
        raw=read(f)
        msg=raw['choices'][0]
        finish=msg['finish_reason']; visible=msg['message']['content'] or ''
    else:
        assert f.with_suffix('.error').exists()
        finish='error';visible=''
    assert action in ('pass','edit','link','guide')
    if action=='pass':
        assert finish=='stop' and visible.strip() and repl=='-'
        text=visible.strip()
    elif action=='edit':
        assert repl!='-'
        text=repl
    else:
        assert (repl=='-')==(action=='guide')
        text=('' if action=='guide' else repl)+guide[1]+guide[2]
    assert not any(k in text for k in ['<|','image_','说明你','你当时用','你上次用','上次你用','你之前用','很快算','你忘了'])
    assert 30<=len(ids(text))+1<=192 and text[-1] in '？！。?！', (i,text,len(ids(text)))
    refs=re.findall(r'\[(\d+)\]',text)
    sources=[]
    for ref in refs:
        match=[v for v in card(x)['可引用历史'] if v.startswith('['+ref+']\n')]
        assert len(match)==1 and ref!=qid(x), (i,ref)
        assert match[0].split('时间: ')[-1].splitlines()[0]<header(x).split('时间: ')[-1].splitlines()[0]
        sources.append(match[0])
    return dict(i=i,id=x['id'],q=qid(x),action=action,reason=reason,finish=finish,visible=visible,old=x['content'],
        content=text,old_n=len(ids(x['content']))+1,new_n=len(ids(text))+1,citations=sources,relation=guide[0],
        source=sha(f) if f.exists() else sha(f.with_suffix('.error')))

def clean(partial=False):
    a,b,dev=inputs(); rv=reviews(); g=guides()
    details=[transform(i,x,rv[i],g[qid(x)]) for i,x in enumerate(b,1) if i in rv]
    if partial:
        print(len(details),collections.Counter(x['action'] for x in details))
        return
    build()
    assert len(rv)==len(details)==128 and list(rv)==list(range(1,129))
    assert all(read(p)['jobs']==sha(T/'jobs.json') for p in T.glob('*.claim')) and len(list(T.glob('*.claim')))==128
    assert all(x['old']!=x['content'] for x in details)
    new=[dict(y,content=x['content']) for x,y in zip(details,b,strict=True)]
    assert all(x['teacher']==y['teacher'] and x['public']==y['public'] for x,y in zip(b,new,strict=True))
    src=R/'targets'
    src.mkdir(exist_ok=True)
    if not (src/'review.jsonl').exists():lines(src/'review.jsonl',details)
    assert rows(src/'review.jsonl')==details
    summaries={k:dict(collections.Counter(x[k] for x in details)) for k in ['action','finish']}
    summaries.update(old_tokens=sum(x['old_n'] for x in details),new_tokens=sum(x['new_n'] for x in details),
        visible_citations=sum(bool(x['citations']) for x in details),same_public=128,same_teacher=128,
        prompts=sha(T/'jobs.json'),full_review=sha(src/'review.jsonl'),facts=sha(T/'facts.json'),
        components={f.name:sha(f) for f in [SRC/'relations.tsv',*sorted(SRC.glob('review*.tsv'))]})
    freeze('clean',new,summaries)

def freeze(name,fit,summary):
    assert name in ('clean','math','state','evolve','trim','process') and len(fit)==128
    p=R/'targets'/(name+'.jsonl')
    if not p.exists():lines(p,fit)
    assert rows(p)==fit
    info=dict(name=name,n=128,sha=sha(p),max_teacher=max(len(encode(x['teacher'])) for x in fit),
              prior=sha(J/'b.jsonl'),plan=sha(R/'plan.json'),**summary)
    assert info['max_teacher']+192<=32768
    if not p.with_suffix('.json').exists():dump(p.with_suffix('.json'),info)
    assert read(p.with_suffix('.json'))==info and fixture(name)==fit
    print(name,info)

def extend(x,note):
    assert note and '<|' not in note
    before=x['teacher'][-1]['content']
    return dict(x,teacher=[x['teacher'][0],dict(x['teacher'][1],content=before+'\n'+note)])

def math():
    g=guides()
    src=fixture('clean')
    data=[extend(x,'本题数学核对（只供备课）\n'+g[qid(x)][1]+'可先这样问：'+g[qid(x)][2]) for x in src]
    assert all(x['teacher']!=y['teacher'] for x,y in zip(src,data))
    freeze('math',data,dict(guide=sha(SRC/'relations.tsv'),changed=128,same_ce=128,parent=sha(R/'targets/clean.jsonl')))

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='check':clean(True)
        elif k=='clean':clean()
        elif k=='math':math()
        else:raise ValueError(k)
