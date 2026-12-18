"""Exact matched-prefix probes. Only the first branch predicts actual free generation."""
import re
from .trace_test import *
from ..tutor_drift import branch

def bracket_indices(tokens,text,tok):
    parts=[tok.decode([t],skip_special_tokens=False) for t in tokens]
    text0=''.join(parts)
    matches=[m.span(1) for m in re.finditer(r'\[([0-9]+)\]',text0)]
    assert re.findall(r'\[([0-9]+)\]',text0)==re.findall(r'\[([0-9]+)\]',text)
    at=0;digits=[];bracket=[]
    for k,(part,t) in enumerate(zip(parts,tokens,strict=True)):
        if 15<=t<25:
            assert part==str(t-15)
            digits.append(k)
            if any(left<=at<right for left,right in matches):bracket.append(k)
        at+=len(part)
    assert len(bracket)==sum(b-a for a,b in matches)
    return bracket,sorted(set(digits)-set(bracket))

def run(out):
    torch.set_num_threads(2)
    out.mkdir()
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    w=load_file(F/'1216_live.safetensors');v=w['vocab']
    assert read(BASE/'cal01/1216.json')['source']==sha(F/'1216_live.safetensors')
    assert read(BASE/'cal01/1216.json')['output']==sha(BASE/'cal01/1216.safetensors')
    c=load_file(BASE/'cal01/1216.safetensors')
    assert sha(F/'receipt.json')==read(TRACE/'verified.json')['meta']['sha']==RECEIPT
    assert all(sha(TRACE/f)==h for f,h in read(TRACE/'verified.json')['hashes'].items())
    live=lines(F/'live.jsonl')
    base=lines(G/'generate/responses.jsonl')
    queries=lines(G.parent/'panel01/inputs/dev.jsonl')
    dcol=[v.tolist().index(15+i) for i in range(10)]
    rows=[]
    for i in range(0,len(base),4):
        rec=load_file(TRACE/f'batch{i:03d}.safetensors')
        assert lines(TRACE/f'batch{i:03d}.jsonl')==base[i:i+4]
        for j in range(4):
            r=base[i+j];ids=r['tokens'];n=len(ids)
            assert r['prompt']==live[i+j]['prompt'] and r['id']==queries[i+j]['id']==live[i+j]['id']
            x,o,p,s,h,y,target=[rec[k][j,:n] for k in ('logits','other','idx','seen','live','y','live_top')]
            assert y.tolist()==ids and h.dtype==torch.bfloat16
            z=(h.float()@w['B'].bfloat16().float()).bfloat16().float()
            select=lambda a:candidate(x,o,p,v,a,s)
            assert torch.equal(select(0.),y) and torch.equal(select(z),target)
            assert fork(ids,target.tolist())==fork(ids,live[i+j]['tokens'])
            br,num=bracket_indices(ids,r['content'],tok)
            other=sorted(set(range(n))-set(br)-set(num))
            subsets={'bracket':br,'numbers':num,'else':other}
            row=dict(j=i+j+1,id=r['id'],q=queries[i+j]['public'][1]['content'].splitlines()[1][1:-1],
                     count={k:len(loc) for k,loc in subsets.items()},n=n,arms={})
            for key,inc in dict(live=z,cal=z+c['cal'].float(),scale=z*c['scale'].float(),center=z+c['center'].float()).items():
                pred=select(inc)
                stats=dict(first=fork(ids,pred.tolist()),flip={},rel={},to7={})
                for k,loc in subsets.items():
                    stats['flip'][k]=int((pred[loc]!=y[loc]).sum())
                    stats['to7'][k]=int(((pred[loc]!=y[loc])&(pred[loc]==22)).sum())
                    if loc:stats['rel'][k]=relative(inc[loc][:,dcol].double().numpy()).mean(0).tolist()
                row['arms'][key]=stats
            rows.append(row)
    save(out/'rows.json',rows)
    stats={}
    for arm in rows[0]['arms']:
        entry=[r['arms'][arm] for r in rows]
        outarm=dict(changed=sum(r['first'] is not None for r in entry))
        for k in subsets:
            sel=[r for r in entry if k in r['rel']]
            outarm[k]=dict(n=len(sel),tokens=sum(r['count'][k] for r in rows),flip=sum(r['flip'][k] for r in entry),
                      to7=sum(r['to7'][k] for r in entry),mean=np.mean([r['rel'][k] for r in sel],axis=0).tolist())
        cos=[]
        for r in entry:
            if 'bracket' in r['rel'] and 'numbers' in r['rel']:
                a,b=[np.asarray(r['rel'][k]) for k in ('bracket','numbers')]
                cos.append(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))
        outarm['paired']=dict(n=len(cos),cosine=float(np.mean(cos)))
        stats[arm]=outarm
        print(arm,outarm['changed'],outarm['paired'],[(k,outarm[k]['flip'],outarm[k]['to7']) for k in subsets])
    save(out/'summary.json',stats)
    save(out/'done.json',dict(source=sha(TRACE/'verified.json'),cal=sha(BASE/'cal01/1216.safetensors'),
         helper=sha(Path(branch.__file__)),code=sha(Path(__file__)),plan=sha(BASE/'路径约定.md'),files={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
