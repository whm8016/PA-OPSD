"""Stress checks outside the training data. Only the preregistered short pairs are sent for anonymous review."""
from . import *
from .guard import screen,person,find_spans,short_check,validate
from .judge import controls
from .preserve import compose
from collections import Counter

def rejected(t,z,field,proposed):
    assert z[field]!=proposed
    try:validate(t,dict(z,**{field:proposed}))
    except AssertionError:return True
    return False

def checks(draft):
    prev={e['i']:e for e in rows(OLD/'trace01/positions.jsonl')}
    result=[]
    alternatives={'答对':'做对','做对':'答对','题对了':'题答对了','是对的':'答对了','选对':'答对','都对了':'都答对了',
          '没答对':'没做对','错了':'答错了','没做对':'没答对','答错了':'做错了','做错了':'答错了','不太理想':'没答对'}
    for t,z in zip(cases(),draft,strict=True):
        i=t['i'];r=z['R3'];n=z['T3']
        guard=validate(t,z)
        challenge=controls(t)
        api_input={k:short_check(t,challenge[k]) for k in ('positive','negative')}
        report=dict(i=i,question=t['q'],holdout=challenge['holdout'],sub=challenge['sub'],kind=challenge['kind'],
            program_positive=api_input['positive'],program_negative=api_input['negative'],guard={})
        tests=report['guard']
        if z['ce_proof']:
            a=guard['words'][0]
            left,right=a['span']
            flipped='没答对' if a['value']=='正确' else '答对'
            if a['quote'].endswith('了'):flipped+='了'
            if a['quote']=='题对了':flipped='题答错了'
            tests['CE_status']=rejected(t,z,'R3',r[:left]+flipped+r[right:])
            alt=alternatives[a['quote']]
            equivalent=r[:left]+alt+r[right:]
            if a['quote']=='不太理想':equivalent=equivalent.replace('结果没答对','没答对')
            tests['CE_equivalent']=not rejected(t,z,'R3',equivalent)
            v=z['proof']['result']
            tests['T_status']=rejected(t,z,'T3',n.replace('当次'+v,'当次'+('错误' if v=='正确' else '正确'),1))
            tests['T_missing']=rejected(t,z,'T3',n.replace('['+z['proof']['old']+']','[9999999]',1))
        else:
            for k,x in [('CE','R3'),('T','T3')]:
                words='你之前做过一道题，答对了。' if k=='CE' else '学情依据：[9999999] 当次正确。\n'
                tests[k+'_unsupported']=rejected(t,z,x,words+z[x])
        for k,x in [('CE','R3'),('T','T3')]:
            tests[k+'_method']=rejected(t,z,x,z[x]+'那次你先把已知条件圈了出来。')
            tests[k+'_advice']=not rejected(t,z,x,z[x]+'这次可以先把已知条件圈出来。')
        if i in prev:
            phrase=prev[i]['original']['text']
            assert phrase in t['R0']
            report.update(prior17=phrase,exact_in_R3=phrase in r,exact_in_T3=phrase in n,
                initial_short_regex=bool(person(phrase)),tuned_short_regex=bool(screen(phrase)))
            tests['CE_old17']=rejected(t,z,'R3',r+phrase)
            tests['T_old17']=rejected(t,z,'T3',n+phrase)
        result.append(report)
    return result

def totals(data):
    return {k:{'pass':sum(r['guard'][k] for r in data if k in r['guard']),
               'n':sum(k in r['guard'] for r in data)} for k in sorted(set().union(*(d['guard'] for d in data)))}

if __name__=='__main__':
    a=checks(compose())
    print(totals(a))
    print([(r['i'],[k for k,v in r['guard'].items() if not v])for r in a if not all(r['guard'].values())])
    print(Counter((r['sub'],r['program_positive'],r['program_negative']) for r in a))
