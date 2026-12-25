"""Prospective same-model input pairs. Only ranking differs, with an optional shared public support rule."""
import json,sys
from pathlib import Path
from collections import Counter
from .live import cc,fields
from .live_gpu import ROOT,dump,read,sha,rows
from .quality_select import Q,B,F
from .cardpool import lines
from .evidence_card import levels
from .quality_report import V
from transformers import AutoTokenizer

def supported(cur,h):
    earlier=[(p,t) for p,t in enumerate(h,1) if fields(t)['date']<fields(cur)['date']]
    meta=cc.make_card(cur,[t for _,t in earlier])['evidence']
    return list(dict.fromkeys(earlier[v['pos']-1][0] for v in meta.values()))
def run(out):
    base=B/'harness_evidence_20261222_r1/build01'
    raw={r['sample_id']:cc.unpack(r) for r in rows(ROOT/'pool01/public.jsonl')}
    paths=read(F/'release02/bundle/paths.json')
    tk=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    dump(out/'config.json',dict(api=0,gpu=0,public=sha(ROOT/'pool01/public.jsonl'),script=sha(Path(__file__)),
        source=read(Q/'select01/status.json'),prompt=sha(base/'bundle/binding.json')))
    public={};stats={}
    for part in ('train','dev'):
        data=rows(Q/f'select01/{part}.jsonl')
        template=rows(base/(part+'.jsonl'))
        for z,t in zip(data,template,strict=True):
            assert z['id']==t['id']
            cur,h=raw[z['id']]
            anchor=supported(cur,h)
            tiers=levels(cur,h,paths)[2]
            for arm in ['rule','learn']:
                pos=z['positions'][arm][0]
                assert h[pos-1]==z['docs'][str(pos)]
                for suffix,items in [('one',[pos]),('plus',list(dict.fromkeys([pos]+anchor)))]:
                    tag=part+'_'+arm+'_'+suffix
                    before,tail=t['public'][1]['content'].split('学情记录\n')
                    s,post=tail.split('\n',1)
                    obj=json.loads(s)
                    obj.update(可引用历史=[h[j-1] for j in items],原始历史位置=items,
                      与当前题同刻的历史位置=[j for j in items if fields(h[j-1])['date']==fields(cur)['date']],
                      对应知识关系=[tiers[j-1] for j in items])
                    msg=[t['public'][0],dict(role='user',content=before+'学情记录\n'+json.dumps(obj,ensure_ascii=False)+'\n'+post)]
                    public.setdefault(tag,[]).append(dict(id=t['id'],prediction=t['prediction'],public=msg,positions=items))
    for k,z in public.items():lines(out/(k+'.jsonl'),z)
    dump(out/'frozen.json',{k:sha(out/(k+'.jsonl')) for k in public})
    # Read targets only after all paired public selections are on disk.
    gold={z['id']:z['selected'] for z in rows(V)}
    source={z['id']:z['content'] for z in rows(F/'audit01/sft420_evidence_checked.jsonl')}
    for key,data in public.items():
        counts=Counter()
        span=[];details=[]
        for z in data:
            k=z['id'];positions=z['positions'];h=raw[k][1]
            msg=tk.apply_chat_template(z['public'],tokenize=False,add_generation_prompt=True)
            tokens=tk.encode(msg,add_special_tokens=False)
            expected=[x['record'] for x in gold.get(k,[])]
            shown=[h[t-1] for t in positions]
            assert shown==json.loads(z['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])['可引用历史']
            missing=set(expected)-set(shown)
            n=192
            if key.startswith('train_'):
                y=tk.encode(source[k],add_special_tokens=False)+[tk.eos_token_id]
                assert tokens+y==tk.encode(msg+source[k]+tk.eos_token,add_special_tokens=False)
                n=len(y)
            counts.update(n=1,shown=len(positions),needed=len(expected),miss_students=bool(missing),miss_events=len(missing),budget=n)
            span.append(len(tokens)+n)
            details.append(dict(id=k,prompt=len(tokens),budget=n,missing=sorted(missing)))
        stats[key]=dict(counts,max_len=max(span))
        assert max(span)<32768
        if key.endswith('plus') and key.startswith('train'):assert not counts['miss_events']
        lines(out/(key+'_check.jsonl'),details)
    dump(out/'summary.json',stats)
    print(stats)
if __name__=='__main__':run(Path(sys.argv[1]))
