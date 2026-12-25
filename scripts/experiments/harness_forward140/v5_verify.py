"""Independent audit of reused and fresh completions, all frozen inputs, grades and claim counts."""
from .v5_run import R,V,PIN,read,rows,dump,save,sha
from .reparse import parse,deck
from pathlib import Path
from collections import Counter
import sys,json
from statistics import mean
out=Path(sys.argv[1]);folder=R/sys.argv[2]
prior=[R/t for t in sys.argv[3:]]
analysis=read(folder/'status.json');history=read(R/'claims01/status.json')
cards=read(R/'candidate02/config.json')
assert all(sha(Path(k))==v for k,v in cards['source'].items())
assert sha(V/'train01_formal/result/adapter/adapter_model.safetensors')==PIN
assert read(V/'score01/verified.json')['sha']==sha(V/'score01/results.jsonl')
for p in [R/'full01_21592',R/'full01_21647',R/'probe01_21592',R/'probe01_21647']:
    t=read(p/'verified.json')['receipt']
    assert t['adapter']==PIN and t['updates']==t['trainable']==t['grad']==0
    assert t['before']==t['after']
sc,refs=deck.source()
lookup={x['_key']:sc._norm_text(x['content']) for x in refs}
cache={};paths={};grade_rows=[];expense=Counter()
for p in [V/'score01',*prior]:
    cfg=read(p/'config.json')
    assert cfg['model']==deck.MODEL and cfg['url']==deck.GATEWAY and cfg['commit']==deck.UPSTREAM
    if p in prior:
        for f in (p/'calls').glob('*.claim'):
            assert read(f)['model']==deck.MODEL
            expense['calls']+=1
            if f.with_suffix('.error').exists():expense['gateway_errors']+=1
            if f.with_suffix('.json').exists():
                body=read(f.with_suffix('.json'))
                expense['returned']+=1
                expense['tokens']+=body['usage']['total_tokens']
            assert f.with_suffix('.score').exists()
    for f in (p/'calls').glob('*.score'):
        z=read(f)
        if z['scores']:paths[z['key']]=p
dump(out/'config.json',dict(api=0,gpu=0,code=sha(Path(__file__)),upstream=deck.UPSTREAM,grader=deck.GRADER,summary=sha(folder/'status.json'),sources=[str(t) for t in prior]))
grades=rows(prior[-2]/'results.jsonl')+[dict(**x,arm='candidate') for x in rows(prior[-1]/'results.jsonl')]
metrics={(x['i'],x['arm']):x for x in rows(folder/'rows.jsonl')}
assert len(metrics)==len(grades)==560
for g in grades:
    k=g['key'];item=metrics[g['i'],g['arm']]
    assert g['id']==item['id'] and g['gold']==lookup[g['id']] and g['pred']==sc._norm_text(item['reply'])
    parsed=parse(sc,g,cache,paths.get(k))
    assert (parsed or {}).get('scores',{})==item['scores']
    grade_rows.append(dict(i=g['i'],id=g['id'],arm=g['arm'],key=k,raw=parsed))
save(out/'checked.jsonl',grade_rows)
for a,h in history['total'].items():
    stat=analysis['summary'][a]
    for k in ['risk','unknown','supported','cited','direct','strict']:
        assert sum(metrics[i,a][k] for i in range(1,141))==h[k]
        if a!='full' and k!='direct':  # Direct-answer flags have independent counts only.
            up=analysis['paired'][a][k]['ci'];old=history['paired'][a][k]['ci']
            assert max(abs(x-y) for x,y in zip(up,old))<1e-9
    assert sum(metrics[i,a]['n'] for i in range(1,141))==h['tokens']
    assert len([g for g in grade_rows if g['arm']==a and g['raw']])==stat['valid']
mixed=[]
for t in rows(R/'compose01/dev_links.jsonl'):
    z=metrics[t['i'],t['source']]
    assert t['answer']==z['reply'] and t['id']==z['id']
    mixed.append(z)
nums=[x['content'] for x in mixed if x['content'] is not None]
totals=dict(total=len(grade_rows),valid=sum(bool(g['raw']) for g in grade_rows),distinct=len(cache),usage=expense,api=0,
             posthoc=dict(n=len(mixed),valid=len(nums),content=mean(nums),risk=sum(x['risk'] for x in mixed),supported=sum(x['supported'] for x in mixed)))
assert totals['posthoc']['risk']==read(R/'compose01/status.json')['dev']['risk']
dump(out/'status.json',totals);print(totals)
