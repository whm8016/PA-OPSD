"""Exact positive and rejected token spans for an offline training proposal. Never modifies evaluation replies."""
import re,sys
from pathlib import Path
from collections import Counter
from .paths import common,status,HIST,rows,read,digest,bounds,facts,Tokenizer,TOK,add,write
def run(out):
    out.mkdir()
    root=out.parent
    source=root/'source01'
    people={v['i']:v for v in rows(source/'people.jsonl')}
    choices=read(root/'训练片段复核.json')
    allrows={(r['arm'],r['i']):r for r in rows(root/'paths01/labeled.jsonl') if r['arm'] in HIST}
    tok=Tokenizer.from_file(str(TOK))
    bad={i for i in people if status(allrows['phase03',i])=='bad'}
    assert bad==set(map(int,choices))
    result=[]
    for s,(cut,arm,j,begin,end,category,note) in choices.items():
        i=int(s);t=people[i]
        a=allrows['phase03',i];d=allrows[arm,j]
        assert facts(t)[0]==facts(people[j])[0]
        assert t['role']!='confirm' and people[j]['role']!='confirm'
        assert a['text'].count(cut)==1 and d['text'].count(begin)==1
        prefix=a['text'][:a['text'].index(cut)]
        assert prefix.startswith(a['first'])
        fragment=d['text'][d['text'].index(begin):]
        if end:fragment=fragment[:fragment.index(end)]
        assert fragment and note
        # Decode original generated tokens, never re-tokenize proposed text.
        def ids(v,txt):
            return bounds(tok,dict(content=v['text'],tokens=v['tokens']),txt)
        _,k,pre=ids(a,prefix)
        l,r,win=ids(d,fragment)
        raw=a['tokens'][k:]
        if tok.decode(raw[-1:])=='':raw=raw[:-1]
        assert tok.decode(raw,skip_special_tokens=False)==a['text'][len(prefix):]
        assert tok.decode(pre+win,skip_special_tokens=False)==prefix+fragment
        if i!=j:assert not re.search(r'\[\d+\]|之前|当时|那道题',fragment)
        n=common(win,raw)
        assert n<min(len(win),len(raw))
        x=dict(i=i,source=j,arm=arm,q=facts(t)[0],prompt=t['prompt'],prefix=pre,step=win,reject=raw,skip=n,
           k=k,l=l,r=r,case=a['key'],teacher_span=d['key'],kind=category,why=note,shared=prefix,target=fragment)
        add(out/'examples.jsonl',x);result.append(x)
    print('origin',Counter('own_current' if v['arm']=='phase03' and v['source']==v['i'] else 'own_past' if v['i']==v['source'] else 'peer' for v in result))
    print('categories',Counter(v['kind'] for v in result),'tokens',sum(len(v['step']) for v in result))
    write(out/'config.json',dict(n=len(result),entry=digest(__file__),choices=digest(root/'训练片段复核.json'),samples=digest(out/'examples.jsonl')))
if __name__=='__main__':run(Path(sys.argv[1]))
