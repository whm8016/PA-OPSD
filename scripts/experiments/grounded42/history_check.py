"""Audit isolated changes to historical predictions with an independent, text-first reconstruction."""
from collections import defaultdict,Counter
from datetime import datetime
from itertools import groupby
from math import exp,log,log1p
import re
import shutil
from statistics import mean
import sys
import traceback

import numpy as np

from . import R,SRC,read,rows,dump,lines,sha
from ..education21.records import OUT,TABLE,TRAIN,PANEL,EXPECTED

PRIOR=R/'historyswap01'
RUN=OUT/'fit01'
PLAN=R/'同题换人复核补充.md'
GROUPS={'rate':['mu'],'quantity':['total','cold'],'recent':['recent'],
        'main':['mu','total','cold','recent'],'all':['mu','total','cold','recent','interval']}


def near(a,b):
    assert abs(a-b)<1e-10,(a,b)


def history():
    assert all(sha(k)==v for k,v in EXPECTED.items())
    bank={r['question_id']:r['cluster'] for r in rows(TABLE)}
    alltexts={x['sample_id']:x['messages'][1]['content'] for x in rows(TRAIN)}
    clean=rows(R/'targets/stats.jsonl')
    fit=read(PANEL)['fit']
    assert len(fit)==len(clean)==128
    original={}
    physical=[]
    for student,(sid,stats) in enumerate(zip(fit,clean,strict=True),1):
        before,rest=alltexts[sid].split('### CURRENT QUESTION\n')
        cutoff=datetime.fromisoformat(rest.strip().split('\n时间: ')[1].splitlines()[0])
        assert stats['id']==sid and datetime.fromisoformat(stats['cutoff'])==cutoff
        entries=[]
        earliest={}
        for j,r in enumerate(re.finditer(r'(?m)^\[(\d+)\]\n[\s\S]*?^时间: (.*)\n结果: (正确|错误)',before),1):
            q,t,y=r.groups()
            time=datetime.fromisoformat(t)
            if time>=cutoff:
                assert time==cutoff
                continue
            cl=bank[q]
            if earliest.setdefault(cl,time)==time:
                entries.append((time,j,q,int(y=='正确'),cl))
        assert j==199 and entries==sorted(entries)
        count=wins=0
        last=[]
        for stamp,g in groupby(entries,lambda e:e[0]):
            batch=list(g)
            # Do not observe any answer in this timestamp until the whole batch has been predicted.
            base=(4+wins)/(5+count)
            recent=last[-3:]
            ratio=mean([frac for when,frac in recent]+[base])
            hours=0 if not last else (stamp-last[-1][0]).total_seconds()/3600
            if '2021-01'<=stamp.strftime('%Y-%m')<='2021-05':
                for _,j,q,y,cl in batch:
                    assert (student,j) not in original
                    original[student,j]=dict(time=stamp.isoformat(timespec='microseconds'),
                        item=q,cluster=cl,target=y,wins=wins,n=count,rate=base,
                        values=dict(mu=5*base,interval=log1p(hours),recent=5*(ratio-base),
                                    total=log1p(count),cold=float(count==0)))
            count+=len(batch)
            wins+=sum(r[3] for r in batch)
            last.append((stamp,mean(x[3] for x in batch)))
        used=[x for x in entries if x[4]!=bank[stats['q']]]
        assert {x[1] for x in used}==set(stats['positions'])
        assert [sum(x[3] for x in used),len(used)]==stats['eligible']
        assert used[-1][0]==datetime.fromisoformat(stats['dates'][-1])<cutoff
        physical.append(dict(cutoff=cutoff,used=[r[0] for r in used]))
    assert len(original)==14651
    return original,physical


def weights():
    lookup={}
    for k in range(4):
        labels=read(RUN/f'columns{k}.json')
        for g in range(4):
            for month in range(1,6):
                name=f'2021-{month:02d}'
                with np.load(RUN/f'm_{k}_{g}_{name}.npz',allow_pickle=False) as params:
                    coef=dict(zip([labels[c] for c in params['B_cols']],params['B_coef'][1:].tolist(),strict=True))
                    lookup[k,g,name]={s:coef.get('B:'+s,0.) for s in GROUPS['all']}
    return lookup


def cost(p,y):
    return -log(p) if y else -log1p(-p)


def eligible_rows(values):
    index=defaultdict(dict)
    for x in values:
        key=x['item'],x['time'][:7],x['fold'],x['k']
        prior=index[key].get(x['student'])
        if prior is None or (x['time'],x['position'])<(prior['time'],prior['position']):
            index[key][x['student']]=x
    return index


def accuracy(y,both):
    left,right=both
    if left==right:
        return .5
    return float(bool(y)==(left>right))


def compact(r,info):
    return dict(student=r['student'],position=r['position'],n=info['n'],wins=info['wins'],
                value=r['B'],y=r['target'],rate=info['rate'],date=r['time'])


def validate(values,base):
    forecast=rows(RUN/'forecasts.jsonl')
    models=weights()
    pools=eligible_rows(values)
    observed=set()
    edges=[]
    rank={}
    tests=Counter()
    for ix,(x,orig) in enumerate(zip(values,forecast,strict=True)):
        assert x['ix']==ix
        number=x['student']
        k=number,x['position']
        o=base[k]
        assert k==(orig['u']+1,orig['j']) and k not in observed
        observed.add(k)
        assert x['fold']==(number-1)%4 and x['k']==orig['k']
        assert all(o[a]==x[a] for a in ('time','item','target','cluster'))
        assert x['A']==orig['A'] and x['B']==orig['B']
        for a,v in o['values'].items():
            near(x['counts']['B:'+a],v)
        coeff=models[x['k'],x['fold'],x['time'][:7]]
        group=pools[x['item'],x['time'][:7],x['fold'],x['k']]
        expected={r['ix'] for u,r in group.items() if u!=number and r['time']<=x['time']}
        assert len(expected)==len(x['donors']) and expected=={z['ix'] for z in x['donors']}
        ref=x['B']
        observed_z=log(ref/(1-ref))
        label=x['target']
        near(x['original'][0],cost(ref,label))
        near(x['original'][1],(ref-label)**2)
        for d in x['donors']:
            other=values[d['ix']]
            assert (d['donor'],d['time'],d['position'])==(other['student'],other['time'],other['position'])
            f=base[d['donor'],d['position']]
            near(other['A'],x['A'])
            assert f['cluster']==o['cluster'] and f['time']<=o['time']
            dp={name:coeff[name]*(f['values'][name]-v) for name,v in o['values'].items()}
            sims={mode:1/(1+exp(-(observed_z+sum(dp[s] for s in cols)))) for mode,cols in GROUPS.items()}
            for which in ('main','recent','all'):
                near(sims[which],d['p'][which])
            near(sims['all'],other['B'])
            assert ('day'in d['p'])==(x['time'][:10]==d['time'][:10])
            assert ('active'in d['p'])==(min(o['n'],f['n'])>0)
            if 'day' in d['p']:
                near(sims['main'],d['p']['day'])
            if 'active' in d['p']:
                near(sims['main'],d['p']['active'])
            summary=dict(i=ix,student=number,j=d['ix'],donor=d['donor'],item=x['item'],n=o['n'],m=f['n'],
                         enough=min(o['n'],f['n'])>=20,close=abs(o['n']-f['n'])<=5,
                         same_date='day'in d['p'],active='active'in d['p'],same_time=x['time']==d['time'],
                         delta={k:cost(p,label)-cost(ref,label) for k,p in sims.items()})
            edges.append(summary)
            tests['pairs']+=1
            pair=tuple(sorted([ix,d['ix']]))
            if pair not in rank:
                rank[pair]=None
                if label!=other['target']:
                    estimates=dict(A=[x['A'],other['A']],rate=[o['rate'],f['rate']],B=[ref,other['B']])
                    rank[pair]=dict(ix=list(pair),item=x['item'],one=compact(x,o),two=compact(other,f),
                        ranks={a:accuracy(label,v) for a,v in estimates.items()})
        for k in x['results']:
            q=[z['p'][k] for z in x['donors'] if k in z['p']]
            assert x['results'][k]['n']==len(q)
            near(x['results'][k]['ll'],mean(cost(p,label) for p in q or [ref]))
            near(x['results'][k]['brier'],mean((p-label)**2 for p in q or [ref]))
            tests['mode_event']+=1
    assert observed==set(base)
    tests.update(checked=len(values),unique_pairs=len(rank),same_outcome=sum(x is None for x in rank.values()))
    ranked=[rank[k] for k in sorted(rank) if rank[k] is not None]
    return edges,ranked,dict(tests)


def avg_grouped(d):
    return mean(mean(v) for v in d.values())


def aggregate(values,edges,scope):
    keep={'all':lambda e:True,'same_date':lambda e:e['same_date'],'active':lambda e:e['active'],
          'enough':lambda e:e['enough'],'close':lambda e:e['close'],
          'enough_close':lambda e:e['close'] and e['enough']}[scope]
    pairs=defaultdict(list)
    for e in edges:
        if keep(e):
            pairs[e['i']].append(e['delta'])
    out=dict(people=len({values[i]['student'] for i in pairs}),events=len(pairs),
             pairs=sum(map(len,pairs.values())),items=len({values[i]['item'] for i in pairs}))
    for mode in GROUPS:
        full=defaultdict(list)
        selected=defaultdict(list)
        by_target=defaultdict(list)
        for x in values:
            own=x['student']
            choices=pairs.get(x['ix'],())
            v=mean(d[mode] for d in choices) if choices else 0.
            full[own].append(v)
            if choices:
                selected[own].append(v)
                by_target[own].append(x['original'][0])
        assert len(full)==128
        out[mode]=dict(gap=avg_grouped(full),conditional=avg_grouped(selected),base=avg_grouped(by_target))
    return out


def paired_order(ranked):
    result=dict(n=len(ranked))
    for a in ('A','rate','B'):
        people=defaultdict(list)
        questions=defaultdict(list)
        for pair in ranked:
            s=pair['ranks'][a]
            for role in ('one','two'):
                people[pair[role]['student']].append(s)
            questions[pair['item']].append(s)
        result[a]=dict(pairs=mean(p['ranks'][a] for p in ranked),by_item=avg_grouped(questions),
                 by_student=avg_grouped(people),right=sum(p['ranks'][a]==1 for p in ranked),
                 tied=sum(p['ranks'][a]==.5 for p in ranked),students=len(people),items=len(questions))
    assert result['A']['pairs']==.5
    return result


def compare_teacher(physical):
    docs=rows(PRIOR/'current.jsonl')
    positions=[]
    for i,(x,who) in enumerate(zip(docs,physical,strict=True),1):
        assert x['student']==i
        donor=physical[x['other']-1]
        end=who['cutoff']
        positions.append(dict(student=i,other=x['other'],item=x['item'],change=x['gap'],
                 different=x['changed'],later=donor['cutoff']>end,same_day=donor['cutoff'].date()==end.date(),
                 tied=sum(t==end for t in donor['used']),after=sum(t>end for t in donor['used']),
                 strict=max(donor['used'])<end,own_time=end.isoformat(),other_time=donor['cutoff'].isoformat(),
                 latest_used=max(donor['used']).isoformat()))
    def group(rs):
        if not rs:
            return dict(n=0)
        return dict(n=len(rs),mean=mean(x['change'] for x in rs),positive=sum(x['change']>0 for x in rs),
               negative=sum(x['change']<0 for x in rs),after=sum(x['after'] for x in rs),ties=sum(x['tied'] for x in rs))
    changed=[r for r in positions if r['different']]
    summary={'all':group(positions),'changed':group(changed),'strict':group([r for r in changed if r['strict']]),
        'not_strict':group([r for r in changed if not r['strict']]),'same_day':group([r for r in changed if r['same_day']]),
        'same_day_or_earlier':group([r for r in changed if r['same_day'] or not r['later']]),
        'other_current_later':group([r for r in changed if r['later']])}
    assert summary['all']['n']==128 and summary['changed']['n']==101
    return positions,summary


def main(tag):
    assert __debug__ and re.fullmatch('historycheck[0-9]{2}',tag)
    out=R/tag
    out.mkdir()
    shutil.copyfile(SRC/'history_check.py',out/'program.py')
    try:
        assert sha(PLAN)=='62e6bfacfd78261fb99f057494481282882567a38048a4e40cf8be830ff9e09d'
        prev=PRIOR/'summary.json'
        assert sha(prev)=='90059caab2b3cec67a37d8cae7ad7b8ecfcfca207ba765208831d14e60582566'
        source=read(prev)
        assert all(sha(PRIOR/k)==h for k,h in source['hashes'].items())
        assert all(sha(RUN/k)==h for k,h in read(RUN/'status.json')['sha256'].items())
        data,physical=history()
        values=rows(PRIOR/'events.jsonl')
        edges,ranked,tests=validate(values,data)
        scopes={s:aggregate(values,edges,s) for s in ('all','same_date','active','enough','close','enough_close')}
        for s,k in [('all','main'),('same_date','day'),('active','active')]:
            near(scopes[s]['main']['gap'],source['modes'][k]['all']['loss_gap'])
            near(scopes[s]['main']['conditional'],source['modes'][k]['matched']['loss_gap'])
        for k in ('recent','all'):
            near(scopes['all'][k]['gap'],source['modes'][k]['all']['loss_gap'])
        pairs=paired_order(ranked)
        timeline,timecheck=compare_teacher(physical)
        lines(out/'edges.jsonl',edges)
        lines(out/'pair_rank.jsonl',ranked)
        lines(out/'timeline.jsonl',timeline)
        facts=dict(first=ranked[0],miss=next(z for z in ranked if z['ranks']['B']==0))
        summary=dict(scope=scopes,ranking=pairs,checks=tests,teacher=timecheck,cases=facts,plan=sha(PLAN),prior=sha(prev),
                     source={str(p):sha(p) for p in [RUN/'status.json',PANEL,TRAIN,TABLE]},
                     hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()},api=0,gpu=0,updates=0,dev=0)
        dump(out/'verified.json',summary)
        print(tests,pairs,timecheck)
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),'utf8')
        raise


if __name__=='__main__':
    main(*sys.argv[1:])
