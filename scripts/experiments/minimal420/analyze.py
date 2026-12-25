"""Read-only aggregation. No SDK calls. Score on the fixed fit roster only."""
from . import *
from .score import jobs,grade,deck
from .ic import jobs as icjobs,check
from collections import Counter
from statistics import mean
import sys,numpy as np
MAIN=D/'freeze03'
CARD=D/'card03'
KEYS='history_score strategy_score coherence_score comprehension_score'.split()
def pair(vs,keys,measure):
    usable=[v for v in vs if all(v[key].get(measure)!=None for key in keys)]
    if not usable:return {'valid':0,'denominator':len(vs)}
    a,b=keys
    diffs=np.array([v[b][measure]-v[a][measure] for v in usable])
    qid=[v['qid'] for v in usable]
    q,idx=np.unique(qid,return_inverse=True)
    cnt=np.bincount(idx);total=np.bincount(idx,weights=diffs)
    rng=np.random.default_rng(42)
    ix=rng.integers(0,len(q),size=(20000,len(q)))
    boot=total[ix].sum(axis=1)/cnt[ix].sum(axis=1)
    return dict(denominator=len(vs),valid=len(usable),clusters=len(q),mean=diffs.mean().item(),
                ci=np.quantile(boot,[.025,.975]).tolist(),win=int((diffs>0).sum()),tie=int((diffs==0).sum()),loss=int((diffs<0).sum()))
def grade_offline(partial=False):
    scores={v['id']:dict(i=v['i'],id=v['id'],qid=v['qid'],raw={},v1={},v2={}) for v in V if v['id'] in FIT}
    assert len(scores)==128
    logs={};sc,_=deck.source()
    arms=['v1','v2','ic']
    if (D/'recovery').exists():arms.append('recovery')
    for arm in arms:
        folder=D/arm; f=folder/'calls'
        if not partial:
            exits=[folder/'exit.json'] if arm=='recovery' else list(folder.glob('*/exit.json'))
            assert len(exits)==1 and exits[0].is_file(),arm
        claims=list(f.glob('*.claim'));resp=list(f.glob('*.json'))
        assert len(claims)<={'v1':136,'v2':136,'ic':72,'recovery':8}[arm]
        tok=Counter()
        for r in resp:
            y=read(r);assert y['model']==deck.MODEL and r.with_suffix('.claim').exists()
            tok.update({k:y['usage'][k] for k in ['total_tokens','prompt_tokens','completion_tokens']})
        logs[arm]=dict(attempts=len(claims),responses=len(resp),errors=len(list(f.glob('*.error'))),usage=tok)
        if not partial:
            assert all(x.with_suffix('.json').exists() ^ x.with_suffix('.error').exists() for x in claims),arm
            assert len(claims)==len(resp)+logs[arm]['errors'],arm
        if arm=='ic':
            tasks=list(icjobs())
            for path in folder.glob('*/jobs.jsonl'):assert list(rows(path))==tasks
            for task in tasks:
                ok=f/(task['key']+'.ok')
                if not ok.exists():continue
                a=read(ok);m=check(read(f/a['source']))
                assert m==a['scores'] and read((f/a['source']).with_suffix('.claim'))['key']==task['key']
                for name,t in task['items'].items():
                    v=scores[t['id']][t['arm']];x=m[name]
                    assert 'status' not in v
                    v.update(ic=x['correctness_score'],status=x['status'],ic_reason=x['reason'],batch=task['batch'])
            continue
        config=read(folder/'config.json')
        assert config['commit']==deck.UPSTREAM and config['sha']==deck.GRADER and config['model']==deck.MODEL
        label='v1' if arm=='recovery' else arm
        tasks=list(jobs(label,sc))
        if arm=='recovery':
            assert logs['v2']['attempts']==128
            attempts=list(rows(folder/'panel.jsonl'))
            assert all(j in tasks and 'content' not in scores[j['id']]['v1'] for j in attempts)
            assert len({j['id'] for j in attempts})==len(attempts)
            tasks=attempts
        else:
            for path in folder.glob('*/panel.jsonl'):assert list(rows(path))==tasks
        for task in tasks:
            s=grade.last(task,f)
            if not s.get('scores'):continue
            assert s['key']==task['key'] and s['slot']==task['slot']
            file=sorted(f.glob(task['slot']+'.*.score'))[-1]
            assert read(file.with_suffix('.claim'))['key']==task['key']
            raw=read(file.with_suffix('.json'))['choices'][0]['message']['content']
            # Offline replay via original validator, with transport intercepted.
            from unittest.mock import patch
            with patch.object(sc,'chat_completion_with_retry',return_value=raw):
                y,why,err=sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),task['pred'],task['gold'])
            assert y==s['scores'] and why==s['reason'] and not err
            scores[task['id']][label].update(y,content=mean(y[k] for k in KEYS),reason=why)
    cost=sum(v['attempts'] for v in logs.values())
    assert cost<=344 and read(FIXED/'account.json')['calls']+cost<=1000
    agg=dict(calls=cost,combined=656+cost,usage=sum(v['usage']['total_tokens'] for v in logs.values()),ledger=logs,
             endpoint=deck.GATEWAY,model=deck.MODEL,commit=deck.UPSTREAM,grader=deck.GRADER)
    people=[scores[k] for k in FIT]
    metrics=['content',*KEYS,'overall_score','ic']
    for arm in ('raw','v1','v2'):
        result={}
        for key in (['ic'] if arm=='raw' else metrics):
            values=[t[arm][key] for t in people if t[arm].get(key)!=None]
            result[key]=dict(n=len(values),mean=mean(values) if values else None,
                bounds=[(sum(values)+(128-len(values))*b)/128 for b in (1,5)])
        result['ic_status']=Counter(t[arm].get('status','failed') for t in people)
        result['ic_all']=Counter(str(t[arm].get('ic')) for t in people)
        agg[arm]=result
    agg['v2_minus_v1']={k:pair(people,('v1','v2'),k) for k in metrics}
    agg['v2_minus_raw_ic']=pair(people,('raw','v2'),'ic')
    agg['full_content_difference_bounds']=[
        agg['v2']['content']['bounds'][j]-agg['v1']['content']['bounds'][1-j] for j in (0,1)]
    meta={t['id']:t for t in rows(MAIN/'audit.jsonl')}
    def group(v):
        e=V[v['i']-1]
        return ['image' if 'image_' in e['question'] else 'text',
                'outside' if e['outside'] else 'no_outside',
                'initial_flag' if e['tier'] in ('事实或数学冲突','完整或部分代答','无依据过程、用时或统计') else 'rest',
                'long' if meta[v['id']]['lengths'][2]>192 else 'within192']
    agg['descriptive_subgroups']={k:pair([v for v in people if k in group(v)],('v1','v2'),'content')
                                  for k in sorted({g for v in people for g in group(v)})}
    agg['unscored']={a:[t['i'] for t in people if 'content' not in t[a]] for a in ('v1','v2')}
    return scores,agg

def main(tag):
    preview=tag.startswith('preview')
    out=D/tag;out.mkdir()
    dump(out/'plan.json',dict(code=sha(Path(__file__)),preview=preview,panel=FIT,sources=[str(MAIN),str(CARD)],seed=42,bootstrap=20000))
    cfg=read(MAIN/'config.json')
    assert sha(MAIN/'panel.jsonl')==cfg['panel']==sha(D/'freeze01/panel.jsonl')
    for name in ('candidate','audit'):assert sha(MAIN/(name+'.jsonl'))==cfg[name]
    assert sha(CARD/'added.jsonl')==sha(D/'card02/added.jsonl')
    cc=read(CARD/'status.json');assert not cc['fit_overlap'] and cc['source']==cfg['candidate']
    assert all(sha(CARD/k)==v for k,v in cc['digests'].items())
    allscores,report=grade_offline(preview)
    lines(out/'scores.jsonl',allscores.values())
    dump(out/'summary.json',report)
    print(report['calls'],report['v2_minus_v1']['content'])
    reviews={};first={}
    for pat in ['审查B','审查C','审查D','审查B补','审查D补','审查C复核','审查末补']:
        f=D/(pat+'.jsonl')
        if not f.exists() and preview:continue
        for r in rows(f):
            i=r['i'];reviews[i]=r
            if pat in ('审查B','审查C','审查D'):first[i]=r
    assert len(reviews)==len(first)==420
    steps={v['i']:v for v in rows(D/'首步192.jsonl')}
    supplements={v['i']:v for v in rows(CARD/'added.jsonl')}
    extra={v['i']:v for v in rows(D/'补卡终审.jsonl')}
    aligned=BASE/'history_alignment420_20261222_r1/audit02/alignment.jsonl'
    items=[]
    for t,v,s,al,c,u in zip(rows(MAIN/'audit.jsonl'),V,S,rows(aligned),rows(CARD/'train.jsonl'),rows(MAIN/'candidate.jsonl'),strict=True):
        k=t['id'];i=t['i']
        assert k==al['key']==v['id']==s['id']==u['id']==c['id'] and u==dict(s,content=t['v2'])
        assert reviews[i]['sha']==t['hash']==textsha(u['content']) and not reviews[i]['issues'],i
        if i in steps:
            z=steps[i]
            assert z['sha']==t['hash'] and textsha(t['first192'])==z['prefix_sha'] and z['reached']
        assert (t['lengths'][2]>192)==(i in steps)
        add=supplements.get(i)
        if add:
            assert add['id']==k and extra[i]['sha']==textsha(c['content']) and not extra[i]['issues']
            assert add['content']==c['content']
        else:assert c==u
        if i==311:assert extra[i]['sha']==t['hash'] and not extra[i]['issues']
        q=Q[v['qid']]
        items.append(dict(**t,now=v['question'],old=v['events'],original=v['source_notes'],flags=v['tier'],
            conflict=v['diagnosis_conflict'],prediction=s['prediction'],panel_scores=allscores.get(k),
            match=al['matches'],ties=al['tie'],miss=al['miss']+al['rank'],why=al['selected'],
            supplement=add,step=steps.get(i),proof=q['proof'],slots=q['slots'],review=reviews[i],first=first[i],
            opportunity=v['opportunity']))
    lines(out/'cases.jsonl',items)
    audit=dict(people=len(items),unique=len({v['qid']for v in items}),refs=sum(len(t['refs']) for t in items),
        original_reused=sum(t['source']==t['v2'] for t in items),historical=sum(bool(t['refs']) for t in items),
        epochs=0,first_flags=sum(bool(v['issues']) for v in first.values()),remaining_flags=sum(bool(v['issues']) for v in reviews.values()),
        outside=sum(bool(t['miss'] or t['ties']) for t in items),tied=sum(bool(t['ties']) for t in items),
        visible=sum(len(t['old']) for t in items),empty=sum(not t['old'] for t in items),supplement=len(supplements),
        large=sum(t['over'] for t in items),short20=sum(t['lengths'][2]<.8*t['lengths'][0] for t in items),
        at_most_half=sum(2*t['lengths'][2]<=t['lengths'][0] for t in items),
        reached=sum(t['reached'] for t in steps.values()),student_task=sum(t['student_prompt'] for t in steps.values()),
        missing_task=[i for i,t in steps.items() if not t['student_prompt']],lengths=cfg['stats'],retention=cfg['retained'],
        opportunities=sum(v['opportunity']['usable'] for v in items),
        used_if_available=sum(bool(v['refs']) and v['opportunity']['usable'] for v in items),
        covered=Counter(t['flags'] for t in items if t['panel']),covered_empty=sum(t['panel'] and not t['old'] for t in items))
    assert audit['outside']==187 and audit['tied']==100 and audit['visible']==1017
    dump(out/'audit.json',audit)
    dump(out/'status.json',dict(preview=preview,claims=report['calls'],candidate=cfg['candidate'],card=cc['digests']['train.jsonl'],
         files={f.name:sha(f) for f in out.glob('*.*')},api=0,gpu=False))
if __name__=='__main__':main(sys.argv[1])
