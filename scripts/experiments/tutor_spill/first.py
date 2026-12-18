"""Can the controlled single column preserve a visible history prefix at the first fork?"""
from .paths import *
from ..tutor_repair.task import split,q,H,facts
from collections import Counter

def state(tokens,loc,visible):
    left=loc
    while left and 15<=tokens[left-1]<25:left-=1
    right=loc+1
    while right<len(tokens) and 15<=tokens[right]<25:right+=1
    def digits(x):return ''.join(str(t-15) for t in x)
    prefix=digits(tokens[left:loc])
    code=digits(tokens[left:right])
    return prefix,code,code in visible

def run(out):
    out.mkdir()
    torch.set_num_threads(2)
    dirs=[BASE/'column01',BASE/'paths01',BASE/'credit01']
    for d in dirs:
        assert all(sha(d/name)==h for name,h in read(d/'done.json')['files'].items())
    assert all(sha(TRACE/f)==h for f,h in read(TRACE/'verified.json')['hashes'].items())
    assert sha(F/'receipt.json')==RECEIPT
    assert all(sha(F/f)==h for f,h in read(F/'receipt.json')['hashes'].items())
    w=load_file(F/'1216_live.safetensors')
    v=w['vocab'];c=v.tolist().index(22)
    columns=load_file(dirs[0]/'columns.safetensors')
    matrices={}
    for k,col in columns.items():
        if k.startswith('7_'):
            b=w['B'].clone()
            b[:,c]=col
            matrices[k]=b.bfloat16().float()
    raw=read(dirs[1]/'rows.json')
    brackets={(e['i'],e['k']) for e in read(dirs[2]/'brackets.json')}
    panel=lines(G.parent/'panel01/inputs/dev.jsonl')
    live=lines(F/'live.jsonl')
    base=lines(G/'generate/responses.jsonl')
    items=[];counts={s:Counter() for s in ('live','cal','scale',*matrices)}
    mismatch=[];cases=[]
    for start in range(0,140,4):
        trace=load_file(TRACE/f'batch{start:03d}.safetensors')
        assert lines(TRACE/f'batch{start:03d}.jsonl')==base[start:start+4]
        for j in range(start,start+4):
            x=raw[j];r=panel[j];t=base[j]['tokens']
            assert r['id']==x['id']==live[j]['id']==base[j]['id']
            current,good,bad=facts(r)
            visible={q(p) for p in split(r)[1][H]}
            fs={k:x['arms'][k]['first'] for k in ['live','cal','scale']}
            assert fs['live']==fork(t,live[j]['tokens'])
            logits,other,idx,seen,h=[trace[k][j-start,:len(t)] for k in ('logits','other','idx','seen','live')]
            for k,B in matrices.items():
                alt=candidate(logits,other,idx,v,(h.float()@B).bfloat16().float(),seen).tolist()
                fs[k]=fork(t,alt)
            if fs['live']!=fs['7_original']:mismatch.append(j+1)
            meta={}
            for k,f in fs.items():
                if f is None or (j+1,f[0]) not in brackets:continue
                loc,new=f
                prefix,code,ok=state(t,loc,visible)
                is_digit=new!=None and 15<=new<25
                target=prefix+str(new-15) if is_digit else None
                possible=bool(is_digit and any(s.startswith(target) for s in visible))
                loss=bool(ok and is_digit and not possible)
                group=counts[k];group.update(dict(bracket=1,valid=int(ok),lost=int(loss),seven=int(new==22),lost7=int(loss and new==22)))
                meta[k]=dict(code=code,target=target,in_card=ok,correct=code in good,lost=loss,allows_current=bool(target and current.startswith(target)))
            items.append(dict(j=j+1,first=fs,details=meta))
            if 'live' in meta and fs['live'][1]==22:
                loc=fs['live'][0]
                def classify(f):
                    if f is None or f[0]>loc:return 'preserved'
                    if f[0]<loc:return 'earlier'
                    if f[1]==22:return 'same7'
                    return 'other'
                cases.append(dict(j=j+1,lost=meta['live']['lost'],status={k:classify(f) for k,f in fs.items()}))
    assert len(cases)==20 and len(items)==140
    stat={key:{k:dict(Counter(z['status'][k] for z in cases if key=='all' or z['lost'])) for k in counts} for key in ['all','lost']}
    save(out/'rows.json',items);save(out/'cases.json',cases)
    save(out/'summary.json',dict(counts=counts,mismatch=mismatch,paired=stat))
    save(out/'done.json',dict(code=sha(Path(__file__)),sources=[sha(d/'done.json') for d in dirs],plan=sha(BASE/'分叉复验.md'),files={f.name:sha(f) for f in out.iterdir()}))
    print(counts,mismatch,stat['lost'])

if __name__=='__main__':run(BASE/sys.argv[1])
