"""Additional preflight for old Content folders with nonstandard layouts. No network."""
from . import *
from .eval import deck,origin
from .plan import verify
from collections import defaultdict, Counter
from statistics import mean
import sys

def potential(sc,requests):
    # These are candidates for checking, not a pass to use a different grader or scoring prompt.
    ask={(x['id'],x['pred']):x for x in requests if x['key']}
    keys={x['key']:x for x in ask.values()}
    assert len(ask)==len(keys)
    files=[];matched=[]
    def index(f,candidates,kind):
        candidates=list(candidates)
        files.append(dict(path=origin(f),sha=sha(f),n=len(candidates),kind=kind))
        for v in candidates:
            j=ask.get((v.get('id',v.get('_key')),sc._norm_text(v['content'])))
            if j:
                matched.append(dict(file=origin(f),slot=j['slot'],kind=kind))
    root=R.parent
    for f in sorted(root.glob('*20261216*/*queue01/jobs.jsonl')):
        index(f,rows(f),'legacy_queue')
    for f in sorted(root.glob('*20261216*/content/*/todo.jsonl')):
        index(f,rows(f),'legacy_slots')
    for f in sorted(root.glob('privilege_missing_*/evaluation/*/config.json')):
        c=read(f);p=Path(c['source'])/'generate/responses.jsonl'
        assert sha(p)==c['primary'][r'generate\responses.jsonl']
        index(p,(x for x in rows(p) if x['id'] in c['missing']),'supplement')
    for f in sorted(root.glob('content*2026121*/config.json')):
        c=read(f)
        if 'paths' not in c or c.get('judge')!=deck.MODEL:continue
        for name,path in c['paths'].items():
            p=Path(path);assert sha(p)==c['sha256'][name]
            index(p,rows(p),'legacy_root')
    for f in sorted(root.glob('teacher*20261219*/content/jobs.json')):
        tasks=read(f)
        files.append(dict(path=origin(f),sha=sha(f),n=len(tasks),kind='teacher19'))
        for key,x in tasks.items():
            if key in keys:
                j=keys[key]
                assert j['pred']==x['pred'] and j['gold']==x['gold']
                matched.append(dict(file=origin(f),slot=j['slot'],kind='teacher19'))
    return files,matched

def estimate(out,tag):
    verify();hidden()
    d=R/tag;info=read(d/'verified.json')
    assert info['plan']==sha(R/'plan.json') and info['api']==0
    assert all(sha(d/k)==h for k,h in info['manifest'].items())
    sc,refs=deck.source()
    requests=rows(d/'requests.jsonl');proven=read(d/'reuse.json')
    assert len(requests)+len(proven)==info['n']
    assert all(sha(x['source'])==x['sha'] for x in proven.values() if 'source' in x)
    byid={r['_key']:sc._norm_text(r['content']) for r in refs}
    assert len(byid)==140
    slots={};alljobs=[]
    for runner in info['runners']:
        arm=runner.split('_')[0]
        subset=rows(d/(arm+'.jsonl'))
        assert len(subset)==140 and {z['id'] for z in subset}==set(byid)
        for x in subset:
            assert x['gold']==byid[x['id']] and deck.bind(sc,x['pred'],x['gold'])==x['key']
            assert x['slot'] not in slots
            slots[x['slot']]=x;alljobs.append(x)
    assert all(j==slots[j['slot']] for j in requests)
    assert set(slots)==set(proven)|{j['slot'] for j in requests}
    for slot,x in proven.items():
        if 'repeat' in x:
            a=slots[slot];b=slots[x['repeat']]
            assert all(a[k]==b[k] for k in ['id','key','pred','gold'])
    files,extra=potential(sc,requests)
    active={j['key'] for j in requests if j['key']}
    assert not active & {slots[k]['key'] for k,v in proven.items() if 'source' in v}
    assert len(active)==info['needed']
    dest=R/out;dest.mkdir()
    dump(dest/'scan.json',dict(files=files,overlaps=extra))
    sent=set()
    sources=Counter()
    for x in alljobs:
        s=x['slot'];key=x['id'],x['key']
        if s in proven:
            v=proven[s]
            sources['repeat' if 'repeat' in v else Path(v['source']).absolute().relative_to(R.parent.absolute()).parts[0]]+=1
        elif x['key']:
            assert key not in sent
            sent.add(key)
        else:sources['blank']+=1
    assert sum(sources.values())+len(sent)==info['n']
    local=[]
    for folder in [R.parent/'dk_privilege25_20261221_r1/content',R.parent/'ic_20261221_r1/prep04/official']:
        cfg=read(folder/'config.json')
        assert cfg['model']==deck.MODEL and cfg['url']==deck.GATEWAY and cfg['max_tokens']==2500
        for p in sorted((folder/'calls').glob('*.json')):
            x=read(p);assert x['model']==deck.MODEL
            local.append(x['usage']['total_tokens'])
    data=dict(dry=sha(d/'verified.json'),api=0,plan=info['plan'],n=info['n'],
              old_extra_files=len(files),old_extra_rows=sum(x['n'] for x in files),potential_matches=len(extra),
              primary_scored=read(R/'index03/verified.json')['n'],by_source=dict(sources),needed=len(sent),
              usage_n=len(local),usage_per_call=mean(local),approx_tokens=round(len(sent)*mean(local)),
              attempts_at_two_percent=round(len(sent)*.02),maximum_prior_to_consent=1000,
              file_check=sha(dest/'scan.json'),source=sha(__file__))
    dump(dest/'verified.json',data)
    print(data)
if __name__=='__main__':estimate(*sys.argv[1:])
