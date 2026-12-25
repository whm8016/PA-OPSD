"""Re-use historical out-of-fold logits to check the value of an individual record at the same item."""
from collections import defaultdict
from datetime import datetime
import math
import re
import shutil
import statistics
import sys
import traceback

import numpy as np

from ..education21 import records as rec
from . import R,SRC,read,rows,sha,lines,dump

SOURCE=rec.OUT/'fit01'
POLICY=R/'同题换人历史复核约定.md'
POLICY_SHA='fd24f626e5891f26dc5f81a1023c4c05a406bbac6e70ba0192267b462a95d02a'
HISTORY_FIELDS={'B:mu','B:total','B:cold','B:recent','B:interval'}
MODES=('main','all','recent','day','active')


def equal(a,b,tol=1e-11):
    if not math.isclose(a,b,abs_tol=tol,rel_tol=0):
        raise ValueError((a,b))


def preflight():
    assert sha(POLICY)==POLICY_SHA
    anchors=(SOURCE/'status.json',SOURCE/'forecasts.jsonl',rec.OUT/'audit01/verified.json',
             R/'experience01/conditions.jsonl',R/'targets/stats.jsonl')
    digests=re.findall(r' ([0-9a-f]{64})$',POLICY.read_text('utf8'),re.M)
    assert len(digests)==5
    assert all(sha(p)==h for p,h in zip(anchors,digests,strict=True))
    status=read(anchors[0])
    assert status['state']=='done' and all(sha(SOURCE/f)==h for f,h in status['sha256'].items())
    assert sha(SOURCE/'code/records.py')==sha(SRC.parent/'education21/records.py')
    proof=read(anchors[2])
    assert proof['ok'] and proof['n']==14651 and proof['users']==128
    assert all(sha(p)==h for p,h in rec.EXPECTED.items())
    return {str(p):h for p,h in zip(anchors,digests,strict=True)}


def logit_to_p(z):
    return min(1-1e-6,max(1e-6,1./(1.+math.exp(-z))))


def decompose(e,params,static,past):
    # Keep the interval separate. The new teacher counts did not contain this feature.
    assert set(past)==HISTORY_FIELDS
    terms={}
    for a in ('A','B'):
        bias,lut=params[a]
        terms[a]=bias+math.fsum(lut.get(k,0.)*v for k,v in static.items())
        if a=='A':
            equal(logit_to_p(terms['A']),e['A'])
    _,coef=params['B']
    values={k:coef.get(k,0.)*v for k,v in past.items()}
    main=sum(values[k] for k in sorted(HISTORY_FIELDS-{'B:interval'}))
    out=dict(base=terms['B'],interval=values['B:interval'],recent=values['B:recent'],
             main=main,cold=bool(past['B:cold']),raw=dict(past))
    equal(logit_to_p(out['base']+out['interval']+main),e['B'])
    return out


def prepare(people):
    pred=rows(SOURCE/'forecasts.jsonl')
    assert len(pred)==14651 and len({(x['u'],x['j']) for x in pred})==14651
    features={}
    for p in people:
        assert p['cur']['y']==0
        for e,feat in rec.replay(p):
            assert e['j']<200 and e['t']<p['cur']['t']
            if not ('2021-01'<=e['t'][:7]<='2021-05'):
                continue
            key=e['u'],e['j']
            assert key not in features
            features[key]=(e,feat[0],feat[1])
    assert len(features)==len(pred)
    visited=set()
    for k in range(4):
        training=rows(SOURCE/f'rows{k}.jsonl')
        assert all(x['k']!=k for x in training)
        names=read(SOURCE/f'columns{k}.json')
        assert len(names)==len(set(names))
        for g in range(4):
            for m in range(1,6):
                month=f'2021-{m:02d}'
                with np.load(SOURCE/f'm_{k}_{g}_{month}.npz',allow_pickle=False) as saved:
                    train={i for i,x in enumerate(training) if x['u']%4!=g and x['t'][:7]<month}
                    held={i for i,x in enumerate(pred) if x['u']%4==g and x['t'][:7]==month and x['k']==k}
                    assert set(saved['fit'])==train and set(saved['test'])==held
                    assert not {training[i]['cluster'] for i in train}&{pred[i]['cluster'] for i in held}
                    assert held and train and not (held&visited)
                    params={}
                    for a in ('A','B'):
                        theta=saved[a+'_coef'].tolist()
                        params[a]=(theta[0],dict(zip((names[v] for v in saved[a+'_cols']),theta[1:],strict=True)))
                    assert not HISTORY_FIELDS.intersection(params['A'][1])
                    for i in held:
                        x=pred[i]
                        e,static,past=features[x['u'],x['j']]
                        assert all(x[key]==e[key] for key in ('u','j','q','t','cluster','k','y'))
                        x.update(decompose(x,params,static,past))
                        x['ix']=i
                        x['static']=static
                    visited.update(held)
    assert len(visited)==len(pred)
    return pred


def key(x):
    return x['q'],x['t'][:7],x['u']%4,x['k']


def choose(x,group):
    # Eligibility depends only on item, month/folds, different children and nonlater timestamps.
    chosen={}
    for z in group:
        assert key(x)==key(z)
        if z['u']==x['u'] or z['t']>x['t']:
            continue
        prev=chosen.get(z['u'])
        if prev is None or (z['t'],z['j'])<(prev['t'],prev['j']):
            chosen[z['u']]=z
    return [chosen[u] for u in sorted(chosen)]


def counterfactual(x,z):
    assert x['u']!=z['u'] and z['t']<=x['t'] and key(x)==key(z)
    assert x['cluster']==z['cluster'] and x['static']==z['static']
    equal(x['A'],z['A'])
    equal(x['base'],z['base'])
    value=logit_to_p(x['base']+x['interval']+z['main'])
    full=logit_to_p(x['base']+z['interval']+z['main'])
    equal(full,z['B'])
    recent=logit_to_p(x['base']+x['interval']+x['main']-x['recent']+z['recent'])
    values=dict(main=value,all=full,recent=recent)
    if x['t'][:10]==z['t'][:10]:
        values['day']=value
    if not x['cold'] and not z['cold']:
        values['active']=value
    return dict(ix=z['ix'],donor=z['u']+1,position=z['j'],time=z['t'],p=values)


def losses(p,y):
    assert 0<p<1 and y in (0,1)
    return -math.log(p) if y else -math.log1p(-p),(p-y)**2


def evaluate(pred):
    groups=defaultdict(list)
    for x in pred:
        groups[key(x)].append(x)
    output=[]
    for x in pred:
        donors=[counterfactual(x,z) for z in choose(x,groups[key(x)])]
        orig=losses(x['B'],x['y'])
        values={k:[] for k in MODES}
        for d in donors:
            for k,p in d['p'].items():
                values[k].append(losses(p,x['y']))
        record=dict(ix=x['ix'],student=x['u']+1,position=x['j'],item=x['q'],time=x['t'],
                    target=x['y'],cluster=x['cluster'],fold=x['u']%4,k=x['k'],counts=x['raw'],
                    A=x['A'],B=x['B'],original=orig,donors=donors)
        record['results']={k:dict(n=len(v),ll=statistics.mean(w[0] for w in v) if v else orig[0],
            brier=statistics.mean(w[1] for w in v) if v else orig[1]) for k,v in values.items()}
        output.append(record)
    return output


def summarize(values,mode,matched):
    subset=[r for r in values if not matched or r['results'][mode]['n']]
    if not subset:
        return dict(events=0,students=0)
    counts=defaultdict(list)
    for r in subset:
        v=r['results'][mode]
        counts[r['student']].append([*losses(r['A'],r['target']),*r['original'],v['ll'],v['brier']])
    a,ab,b,bb,d,db=np.mean([np.mean(x,axis=0) for x in counts.values()],axis=0).tolist()
    return dict(events=len(subset),students=len(counts),questions=len({x['item'] for x in subset}),
                clusters=len({x['cluster'] for x in subset}),correct=sum(x['target'] for x in subset),
                recipients=len({x['student'] for x in subset if x['results'][mode]['n']}),
                pairs=sum(x['results'][mode]['n'] for x in subset),A=a,A_brier=ab,B=b,B_brier=bb,
                changed=d,changed_brier=db,loss_gap=d-b,brier_gap=db-bb)


def drops(values):
    # Leave one student out on BOTH sides. Excluding an item cluster removes only its recipient rows.
    ids=np.asarray([x['student'] for x in values])
    labels,keys=np.unique([r['cluster'] for r in values],return_inverse=True)
    n=len(values)
    edges=[(r['ix'],d['donor'],losses(d['p']['main'],r['target'])[0]-r['original'][0]) for r in values for d in r['donors']]
    assert edges
    ix,zz,ds=map(np.array,zip(*edges))
    def means(person):
        mask=zz!=person
        kept=ix[mask]
        return np.bincount(kept,weights=ds[mask],minlength=n)/np.maximum(1,np.bincount(kept,minlength=n))
    def avg(y,keep):
        cnt=np.bincount(ids[keep],minlength=129)
        total=np.bincount(ids[keep],weights=y[keep],minlength=129)
        return float(np.mean(total[cnt>0]/cnt[cnt>0]))
    delta=means(0)
    persons={str(u):avg(means(u),ids!=u) for u in range(1,129)}
    items={str(cl):avg(delta,keys!=k) for k,cl in enumerate(labels)}
    return dict(primary=avg(delta,ids>0),student=persons,cluster=items)


def teacher_side(people):
    prompts=rows(R/'experience01/conditions.jsonl')
    facts=rows(R/'targets/stats.jsonl')
    observed=rows(R/'inspect01/rows.jsonl')
    assert sha(R/'inspect01/rows.jsonl')==read(R/'inspect01/summary.json')['records']
    assert sha(R/'check01/rows.jsonl')==read(R/'check01/stats.json')['source']
    forwards=rows(R/'check01/rows.jsonl')
    details=[]
    for i,(x,w,a,v,p) in enumerate(zip(prompts,facts,observed,forwards,people,strict=True),1):
        assert x['i']==a['i']==v['i']==i and x['id']==p['sample_id']==w['id']==v['id']
        j=x['swap']
        assert j==a['other'] and p['cur']['q']==facts[j-1]['q']==v['q'] and p['cur']['y']==0
        c=x['prompts']
        assert c['state'][:-1]==c['shuffled'][:-1]
        own,other=c['state'][-1]['content'],c['shuffled'][-1]['content']
        z=facts[j-1]
        assert own.endswith(w['text']) and other.endswith(z['text'])
        assert own[:-len(w['text'])]==other[:-len(z['text'])]
        assert (own!=other)==x['different']==(i!=j)
        diff=v['arms']['state']['question']-v['arms']['shuffled']['question']
        equal(diff,a['swap'])
        details.append(dict(student=i,other=j,item=v['q'],changed=i!=j,gap=diff,
             own={k:w[k] for k in ('eligible','recent','leaf','same_math')},
             substitute={k:z[k] for k in ('eligible','recent','leaf','same_math')},
             other_time_later=z['cutoff']>w['cutoff']))
    return details


def main(tag):
    assert __debug__ and re.fullmatch('historyswap[0-9]{2}',tag)
    d=R/tag
    d.mkdir()
    shutil.copyfile(SRC/'history_swap.py',d/'program.py')
    try:
        locked=preflight()
        people=rec.inputs()
        assert len(people)==128
        values=evaluate(prepare(people))
        lines(d/'events.jsonl',values)
        full={k:{scope:summarize(values,k,scope=='matched') for scope in ('all','matched')} for k in MODES}
        for arm in ('A','B'):
            ref=read(SOURCE/'summary.json')['groups'][arm]
            equal(ref['ll'],full['main']['all'][arm])
            equal(ref['brier'],full['main']['all'][arm+'_brier'])
        sensitivity=drops(values)
        equal(full['main']['all']['loss_gap'],sensitivity['primary'])
        dump(d/'deletion.json',sensitivity)
        span={k:[min(v.values()),max(v.values())] for k,v in sensitivity.items() if k!='primary'}
        teachers=teacher_side(people)
        lines(d/'current.jsonl',teachers)
        t=dict(n=len(teachers),changed=sum(x['changed'] for x in teachers),
               gap=statistics.mean(x['gap'] for x in teachers),better=sum(x['gap']>0 for x in teachers),
               worse=sum(x['gap']<0 for x in teachers),later=sum(x['other_time_later'] for x in teachers))
        assert t['n']==128 and t['changed']==101
        out=dict(date=datetime.now().astimezone().isoformat(),sign='swap minus own history NLL. Teacher gap is own minus swap log probability.',
                 modes=full,deletion_range=span,teacher=t,plan=POLICY_SHA,source=locked,
                 hashes={p.name:sha(p) for p in d.iterdir() if p.is_file()},fits=0,updates=0,api=0,dev=0)
        dump(d/'summary.json',out)
        print(full['main'],span,t)
    except Exception:
        (d/'error.txt').write_text(traceback.format_exc(),'utf8')
        raise


if __name__=='__main__':
    main(*sys.argv[1:])
