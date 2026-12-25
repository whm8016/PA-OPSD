"""Offline only, teacher reversals on identical step pairs versus final student choices."""
from collections import Counter,defaultdict
from .common import ROOT, read, write, rows, lines, use, sha
from .score import category
PLAN='教师翻转传递核对.md'

def describe(row,arm,seed):
    n,m=(row[tag+arm+'_'+seed] for tag in ('n',''))
    assert n['id']==m['id'] and not (n['tie'] or m['tie'])
    return dict(switch=category(n['margin'],m['margin']),N=n['margin'],M=m['margin'],
                margin=m['margin']-n['margin'],prob=m['prob']-n['prob'],first=m['first']-n['first'])

def run(out,report,prior,old,observed):
    entries=rows(use(report,'samples.jsonl'))
    panel=read(use(report,'report.json'))
    pre={wave:{(x['idx'],x['k'],x['arm']):x for x in rows(use(src,'samples.jsonl'))}
                   for wave,src in [('prior',prior),('old',old)]}
    feedback={x['idx']:x for x in rows(use(observed,'samples.jsonl'))}
    result=[];buckets=defaultdict(list)
    assert len(entries)==124 and len(feedback)==28
    for row in entries:
        t=row['origin'];i=t['idx'];w=t['wave'];c=t['cut'];s=t['layer']
        record={a:pre[w][i,c,a] for a in 'PNM'}
        assert all(x['q']==t['q'] and x['cluster']==t['cluster'] and x['margin']!=0 for x in record.values())
        assert record['P']['margin']==t['margin']==t['public']
        A={a:r['margin'] for a,r in record.items()}
        assert A['M']-A['N']==t['teacher']
        student={arm+'_'+seed:describe(row,arm,seed) for arm in ('live','fixed') for seed in ('42','314')}
        item={k:t[k] for k in ('id','q','idx','cluster','group','layer','reached','wave')}
        item.update(teacher=A,student=student)
        if w=='prior':
            v=feedback[i]
            assert v['q']==t['q'] and v['layer']==s and v['seen']==t['reached']
            item['local']=v.get('change')
            assert v['seen']==(item['local'] is not None)
            item['step']=v['step']
        result.append(item)
        for a in 'PN':
            label=category(A[a],A['M'])
            for key in (w,w+'_'+s):
                buckets[key+'_'+a+'M_'+label].append(item)
    table={}
    for k,vv in sorted(buckets.items()):
        assert len(vv)==len(set(x['id'] for x in vv))
        arms={k:Counter(x['student'][k]['switch'] for x in vv) for k in vv[0]['student']}
        table[k]=dict(n=len(vv),questions=len(set(x['q'] for x in vv)),arms=arms,ids=[x['id'] for x in vv])
        if k in ('prior_NM_wr','old_NM_wr','prior_NM_rw','old_NM_rw'):
            print(k, len(vv),arms)
    for k in ('prior','prior_e','prior_p','old','old_e','old_p'):
        for a in 'PN':
            div=[e for z,e in table.items() if z.startswith(k+'_'+a+'M_')]
            assert sum(r['n'] for r in div)==panel[k]['n']
            for arm in ('live','fixed'):
                for b in panel[k]['contrasts'][arm+'-n'+arm]['seeds']:
                    vals=sum((r['arms'][arm+'_'+b['seed']] for r in div),Counter())
                    assert vals==Counter(b['flips'])
    lines(out/'samples.jsonl',result)
    write(out/'report.json',table)
    write(out/'verified.json',dict(source=report,prior=prior,old=old,feedback=observed,plan=sha(ROOT/PLAN),n=len(entries),api=0,steps=0))
