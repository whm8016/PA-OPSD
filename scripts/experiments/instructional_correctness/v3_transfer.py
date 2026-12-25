"""Separate opportunity, reference, use and correctness in the already collected records."""
from collections import Counter
from .v3_input import Path,sys,get,save,many,write,sha,pack
from .v3_metrics import tab,ratio
from .v3_pairs import paired
import numpy as np
def metrics(t):
    local=t['local'];h=t['h'];m=t['m'];f=t['metrics']
    score={int(k):v for k,v in local['old_relevance'].items()}
    visible=set(t['card']['原始历史位置'])
    assert set(score)==visible
    good={pos for pos,y in score.items()if y is not None and y>=2}
    unknown={pos for pos,y in score.items()if y is None or y<0}
    opportunity=bool(good)
    assert opportunity==(local['opportunity']=='available')
    first=set(local['positions'])
    claims=h['result']['claims']if h else []
    links=h['result']['links']if h else []
    touched={x for c in claims for x in c['pos']}
    made=[l for l in links if l['use']=='useful']
    assert first|touched<=visible
    matched=any(set(c['pos']) and set(c['pos'])<=good for c in claims)
    verified=any(set(c['pos']) and set(c['pos'])<=good and c['quote'].strip() and c['quote'] in t['reply']
                 and c['status']=='supported' for c in claims)
    adequate=bool(m and m['check_ok'] and m['score']is not None)
    both=bool(f['effective']and adequate and not m['alert'])
    marks=dict(available=opportunity,none_visible=not visible,other_untested=bool(unknown),
       local_touched=bool(first&good),local_no_scored=bool(first) and first<=unknown,
       receipt=h is not None,identified=bool(claims),judge_touched=bool(touched&good),
       single_supported_set=bool(verified),whole_reference_set=matched,
       judge_touched_unscored=bool(touched&unknown),judge_used=bool(made),all_claims_supported=f['supported'],
       effective=f['effective'],effective_alert=f['effective']and bool(adequate and m['alert']),
       effective_unknown=f['effective']and not adequate,effective_with_checked_ic=both,
       effective_high=bool(f['effective']and any(set(c['pos'])and set(c['pos'])<=good for c in made)))
    assert all(type(v)is bool for v in marks.values())
    assert sum(int(marks[k])for k in ['effective_alert','effective_unknown','effective_with_checked_ic'])==int(f['effective'])
    return dict(arm=t['arm'],i=t['i'],qid=t['qid'],content=t['content'],checked=sorted(good),unknown=sorted(unknown),
        local=sorted(first),judge=sorted(touched),marks=marks,use=made,h_cls=(h or {}).get('label'),
        q=t['current'],reply=t['reply'],ic=m['score']if m else None,local_math=local['m'],notes=local['note'],
        judging=(m or {}).get('result',{}).get('checks',[]))
def run(out,pair):
    f=pair/'rows.jsonl'
    receipt=get(pair/'summary.json')
    assert sha(f)==receipt['files']['rows.jsonl']
    data=[metrics(r)for r in many(f)]
    assert len(data)==280
    both={};output={}
    for part in ('all','available'):
        groups={a:[z for z in data if z['arm']==a and (part=='all' or z['marks']['available'])] for a in ('raw','clean')}
        joined=list(zip(groups['raw'],groups['clean'],strict=True))
        assert len(joined)==(140 if part=='all'else 102)
        assert all(a['i']==b['i']and a['checked']==b['checked'] and a['unknown']==b['unknown'] for a,b in joined)
        names=list(data[0]['marks'])
        mat=np.array([[[z['marks'][k] for k in names]for z in group] for group in joined],dtype=float)
        both[part]=paired(mat,['['+str(x['qid'])+']'for x,y in joined],names)
        output[part]={arm:dict(n=len(g),counts=Counter(k for t in g for k,v in t['marks'].items() if v),
              effective=[r['i']for r in g if r['marks']['effective']])for arm,g in groups.items()}
        for arm,g in groups.items():
            k=output[part][arm]['counts']
            old=receipt['primary'if part=='all'else 'opportunity'][arm]['counts']
            assert k['effective']==old['effective']and k['judge_used']==old['useful']and k['receipt']+old['h_fail']==len(g)
    write(out/'records.jsonl',data)
    tab(out/'compare.csv',[dict(训练组=z['arm'],行号=z['i'],旧评至少2分的位置=z['checked'],未评分位置=z['unknown'],
         初筛指向=z['local'],裁判主张指向=z['judge'],用途判定=z['use'],历史判定=z['h_cls'],各项=z['marks'],IC=z['ic'],
         数学复核=z['judging'],初筛说明=z['notes'],首答=z['reply'],当前题=z['q'])for z in data])
    save(out/'status.json',dict(input=sha(f),api=0,summary=output,paired=both,code=sha(Path(__file__)),
         files={v.name:sha(v) for v in out.iterdir() if v.suffix in ('.csv','.jsonl')}))
    print(pack(output))
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,out.parent/sys.argv[2])
