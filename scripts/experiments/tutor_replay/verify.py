"""Deployment input and output identity checks followed by offline diagnosis."""
import sys,hashlib,random
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from ..tutor_handoff.pack import G,rows,dump,load,digest,write
from ..tutor_handoff.prepare import BUNDLE

def run(src,out):
    out.mkdir()
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    panel=rows(G.parent/'panel01/inputs/dev.jsonl')
    old=rows(G/'generate/responses.jsonl')
    assert digest(BUNDLE/'gold.jsonl')==load(G/'evaluation/config.json')['gold']
    gold=rows(BUNDLE/'gold.jsonl')
    labels=load(G.parent.parent/'bridge_opd_20261213_r3/diagnosis.json')['labels']
    c=load(src/'config.json')
    n=len(c['ids'])
    assert n in [4,12,140]
    meta={};all_cases={};codes={}
    for arm,h in load(src/'done.json').items():
        f=src/(arm+'.jsonl')
        assert digest(f)==h
        mat=np.zeros((4,4),dtype=int)
        records=rows(f)
        for j,r in zip(c['indices'],records,strict=True):
            d=panel[j-1]
            g=gold[j-1]
            assert g['_key']==d['id']==r['id']==old[j-1]['id'] and r['prediction']==d['prediction']
            assert r['prompt']==old[j-1]['prompt'] and len(r['tokens'])<=192 and tok.decode(r['tokens'],skip_special_tokens=True)==r['content']
            mat[labels.index(g['diagnosis']),labels.index(r['prediction'])]+=1
            key=hashlib.sha256((str(j)+'|'+r['content']).encode()).hexdigest()
            all_cases[key]=dict(j=j,question=d['public'][1]['content'].split('\n知识点:')[0],text=r['content'])
            codes.setdefault(j,{})[arm]=key
        counts=mat.sum(1);den=counts+mat.sum(0)
        meta[arm]=dict(labels=labels,confusion=mat.tolist(),support=counts.tolist(),correct=int(mat.trace()),n=n,
                recall=[float(a/b) if b else None for a,b in zip(mat.diagonal(),counts)],
                macro_f1=float((2*mat.diagonal()/den.clip(min=1)).mean()) if counts.min() else None,
                cap=sum(len(r['tokens'])==192 for r in records),empty=sum(not r['content'] for r in records))
    keys=sorted(all_cases);random.Random(1216).shuffle(keys)
    write(out/'blind.jsonl',[dict(idx=i,**all_cases[k]) for i,k in enumerate(keys)])
    dump(out/'mapping.json',{str(j):{m:keys.index(k) for m,k in v.items()} for j,v in codes.items()})
    dump(out/'verified.json',dict(entry=digest(Path(__file__)),source=digest(src/'done.json'),arms=meta,unique=len(keys),api=0))
    print(n,len(keys),list(meta.values())[0],flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root/sys.argv[3],root/sys.argv[2])
