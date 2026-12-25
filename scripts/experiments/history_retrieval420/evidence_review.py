"""Frozen input audit. Labels read only after public packets have been generated."""
import sys,json,statistics
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
from .live_gpu import ROOT,sha,dump,read,rows
from .live import cc,fields
from .evidence_card import inspect
from .evidence_build import source
from .cardpool import lines

def audit(out,build):
    inp=out.parent/build
    frozen=read(inp/'status.json')
    raw={r['sample_id']:cc.unpack(r) for r in rows(ROOT/'pool01/public.jsonl')}
    v=ROOT.parent/'minimal420_20261222_r1/freeze03/audit.jsonl'
    orig=source/'audit01/sft420_evidence_checked.jsonl'
    gold={r['id']:r for r in rows(v)}
    targets={r['id']:r['content'] for r in rows(orig)}
    tests=ROOT.parent/'aligned_harness_20261222_r1/claims04/cases.json'
    challenges={r['id']:r['cases'] for r in read(tests)}
    tk=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    dump(out/'config.json',dict(script=sha(Path(__file__)),source=frozen,labels=sha(v),target=sha(orig),tests=sha(tests),api=0))
    counters={};res={};truth=[]
    for part in ('train','dev'):
        path=inp/(part+'.jsonl')
        assert sha(path)==frozen[part]
        panel=rows(path);length=[];stats=Counter();reviews=[]
        for i,r in enumerate(panel,1):
            k=r['id'];cur,h=raw[k]
            msg=r['public'][1]['content']
            c=json.loads(msg.split('学情记录\n')[1].splitlines()[0])
            shown=[h[p-1] for p in r['positions']]
            assert c['可引用历史']==shown
            b=r['audit']['broad'];levels=r['audit']['tiers']
            leaf=levels['同一完整路径'];parent=levels['仅同父路径']
            stats.update(n=1,shown=len(shown),broad=b[1],same=leaf[1],parent=parent[1],
              broad_no_same=int(b[1]>0 and not leaf[1]),missing=levels['路径缺失且标签重合'][1])
            record=dict(i=i,id=k,broad=b,same=leaf,parent=parent)
            prompt=tk.apply_chat_template(r['public'],tokenize=False,add_generation_prompt=True)
            tokens=tk.encode(prompt,add_special_tokens=False)
            budget=192
            if part=='train':
                content=targets[k];y=tk.encode(content,add_special_tokens=False)+[tk.eos_token_id]
                assert tk.encode(prompt+content+tk.eos_token,add_special_tokens=False)==tokens+y
                budget=len(y)
                expected=[t['record'] for t in gold[k]['selected']]
                assert all(t in shown for t in expected)
                truth.append(dict(id=k,public=r['public'],prediction=r['prediction'],content=content,protocol=r['protocol']))
                chk=inspect(content,cur,h,r['positions'])
                expected_q={fields(t)['qid'] for t in expected}
                base={t['q'] for t in chk['links']}
                expanded=base|{t['q'] for t in chk['review_candidates']}
                records={h[t['pos']-1] for t in chk['links']+chk['review_candidates']}
                stats.update(tokens=budget,needed=len(expected),with_history=bool(expected),double=len(expected)==2,
                    base_hit=len(base&expected_q),base_extra=len(base-expected_q),flag=chk['verdict']=='conflict',
                    expanded_hit=len(expanded&expected_q),expanded_extra=len(expanded-expected_q),
                    event_hit=len(records&set(expected)),event_extra=len(records-set(expected)))
                record.update(expected=expected,reply=content,check=chk)
            else:
                probes={}
                for name,t in challenges[k].items():
                    if name=='reference_against_compact':continue
                    test=inspect(t['reply'],cur,h,t['shown'])
                    assert test['verdict']==t['check']['verdict']
                    counters.setdefault(name,Counter())[test['verdict']]+=1
                    probes[name]=dict(reply=t['reply'],verdict=test['verdict'],shown=t['shown'])
                record.update(probes=probes)
            assert len(tokens)+budget<=32768
            record.update(prompt=len(tokens),budget=budget)
            reviews.append(record)
            length.append(len(tokens))
        stats.update(median=statistics.median(length),max_total=max(t['prompt']+t['budget'] for t in reviews))
        lines(out/(part+'.jsonl'),reviews)
        res[part]=stats
        print(part,stats,flush=True)
    assert res['train']['tokens']==69574 and len(truth)==420 and res['dev']['n']==140
    lines(out/'sft420.jsonl',truth)
    res['probes']=counters
    dump(out/'summary.json',res)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
