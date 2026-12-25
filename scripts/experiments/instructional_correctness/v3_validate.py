"""Offline validation of rerouting, denominators and the most consequential outcome reversals."""
from collections import Counter,defaultdict
from statistics import mean
from .v3_input import Path,sys,sha,get,save,many,write,pack,qid
from .v3_metrics import tab,confusion,ratio
from .v3_pairs import local_h
from .v3_safeguards import route

def candidates(r,task):
    key='history' if task=='h' else 'math'
    old=r['cues'][key]['existing']
    added=r['cues'][key]['expanded']+([] if task=='h' else r['cues']['parts'])
    res=r[task]
    main=res['risk' if task=='h' else 'alert'] if res else None
    if task=='h' and res and res['label'] in ['uncertain','none']:main=None
    return [main,True if old else main,True if old or added else main]

def table(rows):
    res={}
    for task in ('h','m'):
        data=[(t['i'],(t['local']['h']!='S' if task=='h' else t['local']['m']=='E'),candidates(t,task))
              for t in rows if t['local'][task] in ('SCIX' if task=='h' else 'PE')]
        res[task]={name:confusion([(i,flag,c[j]) for i,flag,c in data]) for j,name in enumerate(('judge','existing','expanded'))}
        res[task]['miss_before_hit_after']=[i for i,flag,c in data if flag and not c[0] and c[2]]
        res[task]['additional_reviews']=[i for i,flag,c in data if not c[0] and c[2]]
    return res

def verify(out,paired,cal,ev,second):
    sm=get(paired/'summary.json')
    assert all(sha(paired/k)==v for k,v in sm['files'].items())
    c=get(cal/'summary.json')
    assert all(sha(cal/k)==v for k,v in c['files'].items())
    assert get(second/'status.json')['out']==sha(second/'second.jsonl')
    assert get(ev/'status.json')['rows']==sm['evidence']==sha(ev/'evidence.jsonl')
    changes={(r['arm'],r['i']):r for r in many(second/'second.jsonl')}
    rows=many(paired/'rows.jsonl')
    screen={(v['arm'],v['i']):v for v in many(ev/'evidence.jsonl')}
    assert len(rows)==len(screen)==280
    cx={};claims=[];queue=[];literal=[]
    for a in ['raw','clean']:
        data=[r for r in rows if r['arm']==a]
        assert len(data)==140 and len({r['id'] for r in data})==140
        st=sm['primary'][a];counts=st['counts']
        assert sum(st['history_labels'].values())==140 and sum(st['scores'].values())==140
        assert counts['m_scored']+counts['m_insufficient']+counts['m_empty']+counts['m_fail']==140
        assert counts['effective']<=counts['supported']<=counts['cited']<=140-counts['h_fail']
        assert counts['effective']<=counts['order_effective']<=counts['no_time_effective']
        assert counts['risk']<=counts['cited'] and counts['effective']<=counts['upper']
        assert counts['risk']+counts['loose_supported']<=counts['cited']
        assert counts['explicit_wrong_to_right']<=counts['plus_praise']
        assert counts['m_alert_verbatim']<=counts['m_alert']<=counts['m_scored']
        assert counts['m_alert_verbatim']<=st['ic_verbatim_n']
        status=Counter();spans=Counter();outcomes=Counter();recent=Counter()
        for r in data:
            i=r['i'];v=r['local'];h=r['h'];m=r['m'];hit=r['metrics']
            assert v==screen[a,i] and r['cues']==route(r)
            assert r['eos'] in [151643,151645] and 1<r['n']<=384 and r['reply'].strip()
            if h:
                cl=h['result']['claims']
                status.update(t['status'] for t in cl)
                spans.update('claim_exact' if t['quote'] and t['quote'] in r['reply'] else 'claim_miss' for t in cl)
                for t in cl:
                    claims.append(dict(组别=a,行号=i,类型=t['kind'],状态=t['status'],原文=t['quote'],陈述=t['claim'],
                         原句存在=bool(t['quote'] and t['quote'] in r['reply']),位置=t['pos'],原因=t['reason']))
                if hit['reversed']:outcomes['judge_outcome']+=1
            if v['time']['type']=='history':
                recent['total']+=1
                if not h:recent['failed']+=1
                elif any(c['kind']=='time' for c in cl):recent['time_extracted']+=1
                else:recent['omitted_time']+=1
            if v['outcome']:
                p,q=v['outcome'];evtext=r['card']['可引用历史'][r['card']['原始历史位置'].index(p)]
                assert evtext.endswith('错误') and q in r['reply'] and v['occurrences'][str(qid(evtext))]==[p]
                direct=v['outcome_literal']
                literal.append(dict(组别=a,行号=i,旧题题号=qid(evtext),位置=p,原话=q,明确做对=direct,
                    官方Content=r['content'],官方历史=r['history_util'],旧题原文=evtext,首答=r['reply'],
                    识别到正误冲突=hit['reversed'],同一位置识别正误冲突=bool(h and any(c['kind']=='outcome' and c['status']=='contradicted' and p in c['pos'] for c in cl)),
                    任一历史风险=hit['risk'],历史请求失败=not h))
            if (hit['h_review'] or hit['m_review'] or v['outcome'] or
               (v['m']=='E' and not hit['m_alert']) or (v['h'] in 'CIX' and not hit['risk'])):
                queue.append(dict(组别=a,行号=i,题号=r['qid'],正误提醒=bool(v['outcome']),数学漏查候选=v['m']=='E' and not hit['m_alert'],
                   历史漏查候选=v['h'] in 'CIX' and not hit['risk'],历史警告=h['flags'] if h else '请求失败',数学警告=m['flags'] if m else '请求失败',
                   规则核对=r['cues'],初筛原文=v['note'],补充=changes.get((a,i),{}).get('note',v['special']),首答=r['reply']))
        new=[dict(r,local=dict(r['local'],**{k:changes.get((a,r['i']),r['local'])[k] for k in ['h','m']})) for r in data]
        edges=[r for r in literal if r['组别']==a and r['明确做对']]
        cx[a]=dict(initial=table(data),second=table(new),claims=status,spans=spans,recent=recent,explicit=dict(n=len(edges),
           missed=[r['行号'] for r in edges if not r['同一位置识别正误冲突']],failed=[r['行号'] for r in edges if r['历史请求失败']],
           official_high=[r['行号']for r in edges if r['官方Content']>=4]),outcomes=outcomes,
           bounds=dict(supported_given_identified=[ratio(counts['supported'],counts['cited']),ratio(counts['supported']+counts['unresolved'],counts['cited'])],
               useful_all=[counts['effective'],counts['upper']+counts['h_fail']],
               alert_sensitivity=[counts['m_alert_verbatim'],counts['m_alert_verbatim']+counts['m_unrated']]))
    assert len(literal)==16 and sum(v['明确做对'] for v in literal)==13
    assert len(sm['missing'])==sum(sm['primary'][a]['counts'][s] for a in ['raw','clean'] for s in ('m_fail','h_fail'))
    assert sm['budget']['unique_ok']+len({row[3] for row in c['missing']+sm['missing']})==804
    tab(out/'history_claims.csv',claims,['组别','行号','类型','状态','原文','陈述','原句存在','位置','原因'])
    tab(out/'outcomes.csv',literal)
    tab(out/'review.csv',queue,['组别','行号','题号','正误提醒','数学漏查候选','历史漏查候选','历史警告','数学警告','规则核对','初筛原文','补充','首答'])
    save(out/'verified.json',dict(cal=sha(cal/'summary.json'),pair=sha(paired/'summary.json'),second=sha(second/'second.jsonl'),
        code=sha(Path(__file__)),n=280,claims=len(claims),queue=len(queue),summary=cx,
        files={f.name:sha(f) for f in out.glob('*.csv')}))
    print('rows',len(rows),'claims',len(claims),'queue',len(queue))
    for a,x in cx.items():print(a,x['explicit'],x['bounds'],x['recent'])
if __name__=='__main__':
    out=Path(sys.argv[1]);verify(out,*(out.parent/f for f in sys.argv[2:]))
