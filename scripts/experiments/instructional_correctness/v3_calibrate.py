"""Compare blinded alerts against prior internal screening and designed minimal pairs."""
from collections import Counter,defaultdict
from .v3_input import Path,sys,save,write,sha,pack
from .v3_metrics import collect,ledger,confusion,tab,BAD
from .v3_safeguards import route

def at_score(v):
    return v<=3 if v is not None else None

def comparisons(real):
    result={}
    for cohort in ['all','matched']:
        rows=[r for r in real if r['old_same'] or cohort=='all']
        subset=[r for r in rows if 'm' in r['keys']]
        positive=lambda r:r['audit']['label']=='error'
        stats=dict(n=len(rows),math_n=len(subset),math_known=sum(positive(r) for r in subset),
                   hist_ref=Counter(r['history_ref'] for r in rows))
        for version in ['old','v2','v3','v3_verbatim']:
            def alert(r):
                if version in ['old','v2']:return at_score(r[version])
                if not r['m']:return None
                if version=='v3_verbatim' and not r['m']['check_ok']:return None
                return r['m']['alert']
            stats['math_'+version]=confusion([(r['i'],positive(r),alert(r)) for r in subset])
        for version in ['v2','v3','v3_verbatim']:
            by=defaultdict(Counter);x=[]
            for r in rows:
                h=r['h']
                if version=='v2':y=r['history2']
                elif h is None:y='failed'
                elif version=='v3_verbatim' and not h['claim_ok']:y='flag'
                else:y=h['label']
                by[r['history_ref']][y]+=1
                if r['history_ref'] in ('unsupported','supported'):
                    x.append((r['i'],r['history_ref']=='unsupported',None if y in ('uncertain','flag','failed','none') else y=='unsupported'))
            stats['hist_'+version]=dict(table=by,**confusion(x))
        result[cohort]=stats
    return result

def probe(p):
    expect=p['expect']
    t=next(iter(p['keys']))
    a=p[t]
    label=expect['label']
    compare=expect.get('use') if t=='h' else expect.get('leak')
    primary=secondary=False
    actual=extra=None
    if a is not None:
        if t=='h':
            actual=a['label']
            if label=='bad':
                primary=a['risk']
            elif label in BAD:
                primary=label in a['statuses']
            else:
                primary=label==actual
            extra=a['use']
        else:
            actual=a['alert']
            primary=actual==label
            extra=a['leak']
        secondary=compare is None or extra==compare
    return dict(i=p['i'],task=t,pair=expect['pair'],expected=label,actual=actual,extra_expected=compare,extra_actual=extra,
       primary=primary,complete=primary and secondary,verbatim=primary and secondary and not a['flags'],
       flags=a['flags'] if a else [['request','failed']],key=p['keys'][t])

def probes_summary(t):
    stats={}
    for task in 'hm':
        rows=[x for x in t if x['task']==task]
        pairs={p:[x for x in rows if x['pair']==p] for p in sorted({x['pair'] for x in rows})}
        assert len(rows)==20 and len(pairs)==10 and all(len(q)==2 for q in pairs.values())
        stats[task]=dict(n=len(rows),unique=len({x['key'] for x in rows}),primary=sum(x['primary'] for x in rows),
                 complete=sum(x['complete'] for x in rows),verbatim=sum(x['verbatim'] for x in rows),
                 pairs_ok=[k for k,v in pairs.items() if all(x['complete'] for x in v)],
                 pairs_missed=[k for k,v in pairs.items() if not all(x['complete'] for x in v)],
                 pairs_verbatim=[k for k,v in pairs.items() if all(x['verbatim'] for x in v)])
    return stats

def main(out,fr,allow_missing=False):
    rows,missing=collect(out.parent,fr,{'cal','probe'})
    assert not missing or allow_missing
    real=[x for x in rows if x['arm']=='cal']
    for r in real:r['cues']=route(r)
    tests=[probe(x) for x in rows if x['arm']=='probe']
    assert len(real)==140 and len(tests)==40
    stats=comparisons(real)
    for c in ('all','matched'):
        src=[r for r in real if c=='all' or r['old_same']]
        for variant in ['existing','expanded']:
            def hit(r,task,dimension):
                j=r[task];cues=r['cues'][dimension]
                if j and j['risk' if task=='h' else 'alert']:return True
                if cues['existing'] or (variant=='expanded' and (cues['expanded'] or (task=='m' and r['cues']['parts']))):return True
                if not j or (task=='m' and j['alert'] is None) or (task=='h' and j['label']=='uncertain'):return None
                return False
            stats[c]['math_queue_'+variant]=confusion([(r['i'],r['audit']['label']=='error',hit(r,'m','math')) for r in src if 'm' in r])
            stats[c]['hist_queue_'+variant]=confusion([(r['i'],r['history_ref']=='unsupported',hit(r,'h','history')) for r in src if r['history_ref'] in ['supported','unsupported']])
    assert (stats['all']['math_known'],stats['all']['math_n'])==(48,67)
    assert (stats['all']['math_old']['tp'],stats['all']['math_v2']['tp'])==(35,34)
    assert stats['matched']['n']==134
    status,requests=ledger(out.parent,verify=True)
    write(out/'requests.jsonl',requests)
    write(out/'audit.jsonl',rows)
    tab(out/'probes.csv',tests)
    tab(out/'real.csv',[dict(行号=r['i'],同原文=r['old_same'],历史旧标=r['history_ref'],原依据=r['note'],
       历史旧判=r['history2'],历史新判=(r['h'] or {}).get('label','failed'),引文警告=(r['h'] or {}).get('flags'),
       数学旧标=r['audit']['label'] if 'm' in r else '',数学旧标理由=r['audit']['note'] if 'm' in r else '',
       旧IC=r['old'],IC2=r['v2'],IC3=(r.get('m') or {}).get('score'),数学警告=(r.get('m') or {}).get('flags'),
       题面=r['current'],首答=r['reply'],历史判据=(r['h'] or {}).get('result'),数学判据=(r.get('m') or {}).get('result'),复核线索=r['cues']) for r in real])
    check=probes_summary(tests)
    save(out/'summary.json',dict(ref=stats,probes=check,missing=missing,budget=status,
        files={f.name:sha(f) for f in out.iterdir() if f.suffix in {'.csv','.jsonl'}},
        scripts={s.name:sha(s) for s in Path(__file__).parent.glob('v3_*.py')}))
    print(pack(stats['all']['math_v3']),pack(stats['all']['hist_v3']),pack(check),pack(status))
if __name__=='__main__':
    out=Path(sys.argv[1])
    main(out,out.parent/sys.argv[2],'--incomplete' in sys.argv)
