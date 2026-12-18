"""Single-logit intervention: independently verify the bracket state and first causal token."""
import sys,re,json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from ..tutor_handoff.pack import G,load,dump,rows,write,digest
from ..tutor_replay.verify import run as verify
from ..tutor_replay.joint_eval import diverge,paired
from ..tutor_repair.task import status,q,split
from .citations import run as citations

def run(root,name,out):
    out.mkdir()
    d=root/name
    meta=load(d/'verified.json')
    n=meta['n']
    a=root.parent/'tutor_replay_20261216_r1/formal'
    assert meta['meta']['updates']==0 and meta['meta']['sha']==digest(a/'receipt.json')
    assert digest(a/'1216_live.safetensors')==meta['meta']['weight']==load(a/'receipt.json')['hashes']['1216_live.safetensors']
    assert all(digest(d/k)==h for k,h in meta['hashes'].items())
    assert n in (4,140)
    assert digest(a/'live.jsonl')==load(a/'receipt.json')['hashes']['live.jsonl']
    old=rows(a/'live.jsonl')[:n]
    info=rows(G.parent/'panel01/inputs/dev.jsonl')[:n]
    gen=out/'generated';gen.mkdir()
    dump(gen/'config.json',dict(ids=[x['id'] for x in old],indices=list(range(1,n+1))))
    write(gen/'live.jsonl',old)
    for arm in ['base','fixed']:write(gen/(arm+'.jsonl'),rows(a/'generated'/(arm+'.jsonl'))[:n])
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    diff=[];summ={};pairs={};conds={}
    for digit in '78':
        arm='skip'+digit
        k=tok.token_to_id(digit)
        new=rows(d/(arm+'.jsonl'))
        write(gen/(arm+'.jsonl'),new)
        log=load(d/(arm+'.json'))
        for j,(r,s,z,c) in enumerate(zip(old,new,log,info,strict=True),1):
            assert r['prompt']==s['prompt'] and r['id']==s['id']==c['id']
            assert z['j']==j and z['digit']==k and z['n']==len(s['tokens'])
            seq=s['tokens'];events={t:(a,b,i,h) for t,a,b,i,h in z['events']}
            text='';where=[]
            for t,y in enumerate(seq):
                if re.search(r'\[[0-9]*$',text):where.append(t)
                text+=tok.decode([y],skip_special_tokens=False)
            assert where==list(events),(j,arm,where,list(events))
            flips=[t for t,(a,b,i,h) in events.items() if i!=h]
            assert all(h==seq[t] and (i==h or k in [i,h]) for t,(a,b,i,h) in events.items())
            pos=diverge(r['tokens'],seq)
            changed=seq!=r['tokens']
            assert bool(flips)==changed
            if changed:
                assert pos==flips[0] and events[pos][2]==r['tokens'][pos] and events[pos][3]==seq[pos]
            ls,rs=[status(c,x['content']) for x in (r,s)]
            diff.append(dict(j=j,q=q(split(c)[0]),arm=arm,changed=changed,at=pos if changed else None,
                event=events.get(pos),n_events=len(where),n_flips=len(flips),first0=ls['first'],first=rs['first'],
                hit0=ls['hit'],hit=rs['hit'],eligible=ls['eligible'],outside0=ls['outside'],outside=rs['outside'],
                n=len(seq),cap=len(seq)==192))
        rr=[x for x in diff if x['arm']==arm]
        counts={key:sum(x[key] for x in rr) for key in ['n_events','n_flips','hit0','hit','outside0','outside','changed','cap','n']}
        summ[arm]=counts
        print(arm,counts,flush=True)
    dump(gen/'done.json',{f.stem:digest(f) for f in gen.glob('*.jsonl')})
    verify(gen,out/'offline')
    if n==140:
        citations(gen,out/'citations')
        data=rows(out/'citations/records.jsonl')
        for a,b in [('skip7','live'),('skip8','live'),('skip7','skip8')]:
            for sub in ['all','eligible']:
                x,y=[[s for s in data if s['arm']==k and (sub=='all' or s['eligible'])] for k in (a,b)]
                assert [s['j'] for s in x]==[s['j'] for s in y]
                pairs[a+'-'+b+'-'+sub]={k:paired([s['q'] for s in x],[int(t[k])-int(u[k]) for t,u in zip(x,y)]) for k in ['first_out','outside','hit','silent','safe']}
    write(out/'diff.jsonl',diff)
    dump(out/'results.json',dict(source=digest(d/'verified.json'),entry=digest(Path(__file__)),plan=digest(root/'约定.md'),summary=summ,paired=pairs))
if __name__=='__main__':
    p=Path(sys.argv[1]);run(p,sys.argv[3],p/sys.argv[2])
