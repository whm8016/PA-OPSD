"""Rebuild genuine training prefixes. No scorer or teacher text is exported."""
from pathlib import Path
import sys
from os.path import commonprefix
from ..tutor_patch.prepare import rows, load, dump, write, digest, H, LAB, G, vary
from ..tutor_handoff.pack import PACK

def cut(sequences):
    n=len(commonprefix(sequences))
    tail=len(commonprefix([s[n:][::-1] for s in sequences]))
    tail=min(tail,min(map(len,sequences))-n-1)
    assert tail>=0
    partial=[s[n:len(s)-tail] for s in sequences]
    assert all(partial) and len(set(map(tuple,partial)))==3
    return sequences[0][:n],partial,tail

def run(out):
    from tokenizers import Tokenizer
    out.mkdir()
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    def enc(s):return tok.encode(s,add_special_tokens=False).ids
    train=rows(PACK/'train.jsonl')
    src=rows(G/'rollouts.jsonl')
    logs={r['id']:r for r in src}
    dev=rows(G.parent/'panel01/inputs/dev.jsonl')
    answers=rows(G/'generate/responses.jsonl')
    question=lambda r:r['public'][1]['content'].splitlines()[1][1:-1]
    assert len(set(r['id'].split('||')[0] for r in train+dev))==560
    assert not set(map(question,train))&set(map(question,dev))
    def item(split,j,r,source,texts):
        prompt=enc(''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in r['public'])+'<|im_start|>assistant\n')
        assert prompt==source['prompt'] and source['id']==r['id']
        assert tok.decode(source['tokens'],skip_special_tokens=True)==texts[0]
        ids=list(map(enc,texts))
        assert all(tok.decode(s,skip_special_tokens=False)==t for t,s in zip(texts,ids))
        common,ys,tail=cut(ids)
        return dict(split=split,j=j,id=r['id'],q=question(r),prompt=prompt,prefix=common,edits=ys,tail=tail,
                    original=texts[0],public=r['public'],texts=texts)
    cases=rows(H/'pack02/train.jsonl')
    from ..tutor_handoff.model import read_tags
    cases=read_tags(H/'pack02','train')
    data=[]
    for j,wrong,fix,style in load(LAB/'train.json'):
        assert j not in (8,63)
        x=cases[j]; r=train[x['i']-1]; assert question(r)==x['q']
        e=x['e']; a=x['ends'][e-2] if e>1 else 0;b=x['ends'][e-1];t=x['t']
        assert e and t[a:b].count(wrong)==1
        texts=[t[:a]+t[a:b].replace(wrong,v)+t[b:] for v in [wrong,fix,style]]
        data.append(item('train',j,r,logs[r['id']],texts))
    assert len(data)==len({r['q'] for r in data})==43
    for i,category,extent,note,*ops in load(LAB/'changes.json'):
        x=answers[i-1]
        texts,_=vary(x['content'],ops)
        data.append(item('dev',i,dev[i-1],x,[texts[k] for k in ['original','fix','wording']]))
    assert len(data)==81 and len({r['q'] for r in data[43:]})==33
    for k,L in [('train',data[:43]),('dev',data[43:])]:
        write(out/(k+'.jsonl'),L)
        print(k,len(L),sum(len(x['prompt'])+len(x['prefix']) for x in L),[sum(len(x['edits'][j]) for x in L) for j in range(3)])
    paths=[G/'rollouts.jsonl',G/'generate/responses.jsonl',PACK/'train.jsonl',G.parent/'panel01/inputs/dev.jsonl',LAB/'train.json',LAB/'changes.json',out/'train.jsonl',out/'dev.jsonl',out.parent/'预案.md',Path(__file__)]
    dump(out/'manifest.json',{str(x):digest(x) for x in paths})
if __name__=='__main__':run(Path(sys.argv[1]))
