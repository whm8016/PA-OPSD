"""Construct matched suffixes from generated tokens without using preferences."""
from itertools import combinations
from collections import Counter
from tokenizers import Tokenizer
from ..dual_transfer.pack import PACK,BASE as PREV,verify,read,load,sha,digest,extract,save,write,Path,sys
from ..lesson_rank.pack import TRAIN
from ...tutor_repair.task import REF,status
BASE=PREV.parent/'math_weight_20261216_r1'

def candidate(x,y,tok):
    if x['text']==y['text']:return 'duplicate'
    if not (x['safe'] and y['safe'] and x['refs']==y['refs']):return 'cite'
    a,b=x['tokens'],y['tokens']
    k=next(i for i,(u,v) in enumerate(zip(a,b)) if u!=v)
    if min(len(a),len(b))-k<12:return 'short'
    if len(REF.findall(tok.decode(a[:k])))!=len(REF.findall(x['text'])) or REF.findall(x['text'])!=REF.findall(y['text']):return 'prefix'
    return k

def prompt(tok,p):
    s=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in p)+'<|im_start|>assistant\n'
    return tok.encode(s,add_special_tokens=False).ids

def run(out):
    out.mkdir()
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    m=load(PACK/'manifest.json')
    assert sha(PACK/'train.jsonl')==m['train'] and sha(PACK/'public.jsonl')==m['dev']
    data=read(PACK/'train.jsonl')
    dev=read(PACK/'public.jsonl')
    assert len(data)==420 and len(dev)==140
    assert len({r['id'].split('||')[0] for r in data+dev})==560
    assert not {extract(t['public'])[0] for t in data}&{extract(t['public'])[0] for t in dev}
    roll=[]
    for f in TRAIN:
        assert sha(f/'rollouts.jsonl')==m['sources'][f.name]['rollouts']
        roll.append({r['id']:r for r in read(f/'rollouts.jsonl')})
        assert len(roll[-1])==420
    counts=Counter();trace=[];pairs=[]
    assert verify(PREV/'pack01')['n']==514
    anchor=read(PREV/'pack01/drafts.jsonl')[0]
    drafts=[dict(anchor,j=-1)]
    for j,t in enumerate(data):
        tb=t['public'];p=prompt(tok,tb)
        stem=tb[1]['content'].split('\n知识点:')[0].split('\n',2)[2]
        z=dict(j=j,id=t['id'],q=extract(tb)[0],public=tb,prompt=p,question=stem)
        entry=dict(j=j,id=t['id'],q=z['q'],reason='image',stats=Counter())
        trace.append(entry)
        if 'image_' in stem:continue
        opts=[]
        for f,idx in zip(TRAIN,roll):
            v=idx[t['id']];a=v['tokens']
            assert p==v['prompt'] and tok.decode(a,skip_special_tokens=False)==v['response']
            if a[-1]!=151645:continue
            assert not {151643,151644,151645}.intersection(a[:-1])
            text=tok.decode(a)
            assert text in t['texts']
            opts.append(dict(tokens=a,text=text,src=f.name,**status(t,text)))
        items=[]
        for i,(x,y) in enumerate(combinations(opts,2)):
            k=candidate(x,y,tok)
            if isinstance(k,str):entry['stats'][k]+=1;continue
            items.append(((abs(len(x['tokens'])-len(y['tokens'])),-k,i),x,y))
        entry.update(complete=len(opts),valid=len(items),reason='no_pair')
        if not items:continue
        (_,rev,_),x,y=min(items)
        entry.update(reason='paired',src=[x['src'],y['src']])
        pairs.append(dict(**z,k=-rev,options=[x,y]))
        for i,v in enumerate([x,y]):
            drafts.append(dict(j=j,i=i,question=stem,text=v['text'],digest=digest(v['text'])))
    questions=sorted({x['q'] for x in pairs},key=lambda q:digest('1216|'+q))
    for x in pairs:x['held']=x['q'] in questions[::5]
    assert len(pairs)>8 and len(questions)>5
    write(out/'trace.jsonl',trace);write(out/'pairs.jsonl',pairs);write(out/'drafts.jsonl',drafts)
    res=dict(counts=Counter(x['reason'] for x in trace),q=len(questions),held=sum(x['held'] for x in pairs),
        hashes={f.name:sha(f) for f in out.iterdir()},n=len(drafts),api=0,plan=sha(BASE/'预案.md'),
        manifest=sha(PACK/'manifest.json'),code=sha(Path(__file__)))
    save(out/'done.json',res);print(res)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
