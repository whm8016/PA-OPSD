"""Offline evaluation only. Release and public predictions must already exist."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,numpy as np
from transformers import AutoTokenizer
from .quality_report import Q,V,F,B
from .live_gpu import ROOT,read,rows,sha,dump
from .live import fields,cc
from .cardpool import lines

def compare(data,a,b,metric):
    groups=defaultdict(list)
    for z in data:
        groups[fields(z['current'])['qid']].append(z['panels'][b][metric]-z['panels'][a][metric])
    counts=np.array([len(v) for v in groups.values()])
    scores=np.array([sum(v) for v in groups.values()])
    sel=np.random.default_rng(42).integers(len(groups),size=(10000,len(groups)))
    ci=np.quantile(scores[sel].sum(1)/counts[sel].sum(1),[.025,.975])
    return dict(n=len(data),clusters=len(counts),delta=int(scores.sum()),ci=ci.tolist())

def run(out):
    root=out.parent; release=root/'release01'
    status=read(release/'status.json')
    assert all(sha(release/f'{p}.jsonl')==status[p] for p in ['train','dev'])
    raw=rows(ROOT/'pool01/public.jsonl')
    targets={z['id']:z for z in rows(B/'harness_evidence_20261222_r1/audit01/sft420.jsonl')}
    support={z['id']:z['selected'] for z in rows(V)}
    train=rows(root/'fit01/oof.jsonl')
    ref=rows(B/'harness_review_20261222_r1/measure01/dev.jsonl')
    golds=[dict(id=t['id'],ref=t['ref']) for t in train]+[dict(id=t['key'],ref=t['refs']) for t in ref]
    dump(out/'config.json',dict(source=status,entry=sha(Path(__file__)),seed=42,api=0,train_evidence=sha(V)))
    tokenizer=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    sft=[];summary={}
    for part,offset in [('train',0),('dev',420)]:
        agg=defaultdict(Counter);counts=Counter();data=[]
        first=rows(Q/f'select01/{part}.jsonl')
        old=rows(F/f'release02/{part}_sft420.jsonl')
        new=rows(release/f'{part}.jsonl')
        for i,(x,a,b) in enumerate(zip(new,first,old,strict=True)):
            z=golds[i+offset];row=raw[i+offset]
            assert x['id']==z['id']==a['id']==b['id']==row['sample_id']
            cur,h=cc.unpack(row);qid=fields(cur)['qid'];assert cur==a['now'] and len(h)==199
            expected={u['record'] for u in support.get(x['id'],[])}
            g=set(z['ref'])
            pub=x['public']; c=json.loads(pub[1]['content'].split('学情记录\n')[1].splitlines()[0])
            assert c['可引用历史']==[h[j-1] for j in x['positions']]
            assert x['positions']==list(dict.fromkeys(x['main']+x['support']))
            assert all(fields(t)['qid']!=qid and fields(t)['date']<=fields(cur)['date'] for t in c['可引用历史'])
            assert all(fields(h[j-1])['date']==fields(cur)['date'] for j in c['与当前题同刻的历史位置'])
            assert pub[0]['role']=='system' and pub[1]['role']=='user' and len(pub)==2
            text=tokenizer.apply_chat_template(pub,tokenize=False,add_generation_prompt=True)
            ids=tokenizer.encode(text,add_special_tokens=False)
            budget=192
            if part=='train':
                t=targets[x['id']]
                assert t['prediction']==x['prediction']
                answer=t['content']
                y=tokenizer.encode(answer,add_special_tokens=False)+[tokenizer.eos_token_id]
                assert ids+y==tokenizer.encode(text+answer+tokenizer.eos_token,add_special_tokens=False)
                budget=len(y);counts['target_tokens']+=budget
                sft.append(dict(id=x['id'],public=pub,prediction=x['prediction'],content=answer,protocol=x['protocol']))
            counts['max_len']=max(counts['max_len'],len(ids)+budget)
            counts.update(n=1,numbered=bool(g),gold=len(g),multiple=len(g)>1,needed=len(expected),cited=bool(expected),
                no_shared=not x['main'],simultaneous=bool(c['与当前题同刻的历史位置']),
                old_same_id=any(fields(h[j-1])['qid']==qid for j in b['support']))
            panels={}
            r,l=a['positions']['rule'],a['positions']['learn']
            prev=b['positions'];full=prev+b['support'];main=x['main']
            # Matched budgets: use only existing positions in legacy when V3 abstains for lack of candidates.
            k=min(len(main),len(prev))
            anchors=[j for j in b['support'] if fields(h[j-1])['qid']!=qid]
            from .rank_harness import evidence
            anchor=evidence(dict(now=cur,h=h))
            assert all(j in x['positions'] for j in anchor)
            for key,pos in dict(rule1=r[:1],learn1=l[:1],v3first=main[:1],rule2=r,learn2=l,
                   v3main=main,oldmain=prev,oldmatched=prev[:k],newmatched=main[:k],anchor=anchor,oldfull=full,
                   v3=x['positions'],ruleplus=list(dict.fromkeys(r+anchor)),learnplus=list(dict.fromkeys(l+anchor))).items():
                docs=[h[j-1] for j in pos]
                q=[fields(t)['qid'] for t in docs]
                hits=len(g&set(q));missing=expected-set(docs)
                score=dict(hit=hits,any=int(hits>0),all=int(bool(g) and g<=set(q)),exact=int(bool(g) and g==set(q)),
                     shown=len(pos),missing=int(bool(missing)),miss_events=len(missing),multi_hit=hits if len(g)>1 else 0,
                     multi_all=int(len(g)>1 and g<=set(q)),blank=int(not pos))
                panels[key]=dict(q=q,pos=pos,**score)
                agg[key].update(score)
            data.append(dict(i=i+1,id=x['id'],current=cur,ref=sorted(g),panels=panels,selected=c['可引用历史'],
                needed=sorted(expected),missing=sorted(expected-set(c['可引用历史'])),tokens=len(ids),budget=budget))
        summary[part]=dict(counts=counts,metrics=agg)
        if part=='dev':
            summary['paired']={a+'_'+b:compare([t for t in data if t['ref']],a,b,'any') for a,b in [('rule1','v3first'),('learn1','v3first'),('oldmatched','newmatched'),('oldfull','v3')]}
        lines(out/f'{part}.jsonl',data)
        print(part,counts,agg['v3'],flush=True)
    dump(out/'summary.json',summary)
    assert len(sft)==420 and len(data)==140 and summary['train']['counts']['target_tokens']==69574
    assert summary['train']['metrics']['v3']['miss_events']==0 and max(summary[k]['counts']['max_len'] for k in ('train','dev'))<32768
    lines(out/'sft420.jsonl',sft)
    dump(out/'status.json',dict(protocol=status['protocol'],sft=sha(out/'sft420.jsonl'),dev=status['dev']))
if __name__=='__main__':run(Path(sys.argv[1]))
