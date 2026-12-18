"""Measure literal overlap of natural rollout and teacher-forced correction prefixes."""
from .panel import *
from collections import Counter
from os.path import commonprefix
def point(x,y,t):
    assert y['id']==x['id'] and x['prompt']==y['prompt']
    ctx=x['context']
    pos=x['pivot']
    target=x['tokens'][pos]
    pref=ctx+x['tokens'][:pos]
    ids=y['tokens']
    first=len(commonprefix([ids,pref]))
    full=t.decode(ids)
    assert full==y['content']
    reached=first==len(pref)
    pred=ids[first] if reached and first<len(ids) else None
    tag='early' if not reached else 'stopped' if pred is None else 'target' if pred==target else 'foil' if pred==x['bad'] else 'other'
    return dict(id=x['id'],q=x['q'],index=x['index'],edit=len(ctx),pivot=len(pref),first=first,
        context_text=full.startswith(t.decode(ctx)),context_tokens=first>=len(ctx),
        prefix_text=full.startswith(t.decode(pref)),reached=reached,tag=tag,
        good=target,bad=x['bad'],actual=pred,
        original=t.decode(ids[max(0,first-6):first+7]),desired=t.decode((ctx+x['tokens'])[max(0,first-6):first+7]))
def stats(data):
    return dict(n=len(data),**{k:sum(x[k] for x in data) for k in ['context_text','context_tokens','prefix_text','reached']},
                tokens=Counter(x['tag'] for x in data))
def run(out):
    out.mkdir()
    orig=ORIG/'rollouts.jsonl'
    assert digest(orig)=='d9464115bfdaf69a6465572683a9e4b6ddc8cb021de3328491485868f388ae49'
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    train,probe=[rows(PIV/'panel01'/(k+'.jsonl')) for k in ['train','probe']]
    m=read(PIV/'panel01/manifest.json')
    for file,h in m['files'].items():assert digest(PIV/'panel01'/file)==h
    results={}
    for arm,source in dict(train=orig,**RAW).items():
        if arm!='train':assert digest(source)==read(BASE/'panel01/manifest.json')['refs'][arm]
        pool={y['id']:y for y in rows(source)}
        data=[]
        for x in train if arm=='train' else probe:
            y=pool[x['id']]
            if arm=='train':
                assert t.decode(y['tokens'],skip_special_tokens=False)==y['response']
                y=dict(y,content=t.decode(y['tokens']))
            data.append(point(x,y,t))
            add(out/(arm+'.jsonl'),data[-1])
        results[arm]=stats(data)
    assert results['train']['n']==32 and results['train']['context_text']==32
    print(results)
    write(out/'stats.json',results)
    write(out/'done.json',dict(api=0,entry=digest(__file__),raw=digest(orig),
        panel=digest(PIV/'panel01/manifest.json'),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
