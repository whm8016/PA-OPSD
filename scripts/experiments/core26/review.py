"""Cross-arm technical audit. Read receipts only. No external inference."""
from . import *
from .plan import verify,DATA,SPECS
from .execute import attest
import sys,math,statistics,itertools

def audit(tag,*jobs):
    plan=verify()
    short=all('_short' in k for k in jobs)
    assert short or all('_full' in k for k in jobs)
    dest=R/tag;dest.mkdir()
    found={};data={};proof={};traces={};n=4 if short else 128
    for name in jobs:
        job=R/name;c=attest(job)
        arm=c['arm'];assert arm not in found and arm!='p0' and c['short']==short
        found[arm]=name;proof[arm]=c
        if c['steps']:
            data[arm]=rows(job/'result/rollouts.jsonl')
            assert len(data[arm])==n
            traces[arm]=rows(job/'result/steps.jsonl')
    assert set(found)==set(SPECS)
    assert len({c['init'] for c in proof.values()})==1
    assert len({c['final'] for c in proof.values()})==7
    assert all(c['diagnosis_fixed_offline']==proof['b0']['diagnosis_fixed_offline'] for c in proof.values())
    assert all(c['dev']==(4 if short else 140) for c in proof.values())
    expected={x['i']:x for x in rows(DATA/'fit.jsonl')}
    seq=[];group_rows=[]
    for j in range(n):
        r={arm:ls[j] for arm,ls in data.items()}
        assert len({x['id'] for x in r.values()})==1 and len({tuple(x['prompt']) for x in r.values()})==1
        i=r['b6']['i'];active=expected[i]['kind']!='X'
        for a,b in [('b1','b2'),('b2','b5'),('b3','b4'),('b4','b6')]:
            assert (r[a]['gold'],r[a]['keep'])==(r[b]['gold'],r[b]['keep'])
        assert (r['b2']['gold']!=r['b4']['gold'])==active
        assert r['b2']['teacher']==r['b4']['teacher'] and r['b5']['teacher']==r['b6']['teacher']
        assert (r['b2']['teacher']!=r['b5']['teacher'])==active
        online=['b2','b4','b5','b6']
        if j<4:
            assert len({tuple(r[a]['tokens']) for a in online})==1
            assert r['b2']['kl']==r['b4']['kl'] and r['b5']['kl']==r['b6']['kl']
        seq.append(dict(i=i,active=active,online_distinct=len({tuple(r[a]['tokens']) for a in online}),
            ce_diff=r['b2']['gold']!=r['b6']['gold'],teacher_diff=r['b2']['teacher']!=r['b6']['teacher']))
    if not short:
        assert proof['b1']['step1']==proof['b3']['step1']
        assert len({proof[k]['step1'] for k in ['b2','b4','b5','b6']})==1
        # Eligibility first changes at zero-based row 10, after the first two complete batches.
        for j in range(8):
            assert seq[j]['online_distinct']==1 and not seq[j]['active']
        assert proof['b2']['step1']!=proof['b1']['step1']
    else:
        assert sum(x['active'] for x in seq)==3
    for arm,c in proof.items():
        if arm not in data:continue
        a=data[arm]
        group_rows.append(dict(arm=arm,source=found[arm],**{k:c[k] for k in
            ['fit','steps','feedback','changed_first','ce_tokens','kl_tokens','ce_err','kl_err','mindelta','reloaded','teacher_unchanged']},
            gpu_seconds=c['seconds'],max_memory_gb=read(R/found[arm]/'result/done.json')['peak']/2**30,
            mean_ce=statistics.mean(x['ce'] for x in a),mean_kl=statistics.mean(x['kl'] for x in a) if c['kl_tokens'] else None,
            rollout_truncated=sum(bool(x['tokens']) and x['tokens'][-1] not in (151645,151643) for x in a),
            early_norm=traces[arm][0]['grad'],late_norm=traces[arm][-1]['grad']))
    lines(dest/'pairs.jsonl',seq);lines(dest/'tech.jsonl',group_rows)
    dump(dest/'verified.json',dict(mode='short' if short else 'full',matched=n,active=sum(x['active'] for x in seq),
        runs=found,plan=sha(R/'plan.json'),code=sha(__file__),artifacts={k:sha(R/v/'verified.json') for k,v in found.items()},
        diagnosis=proof['b0']['diagnosis_fixed_offline'],pre_step1_same=True,api=0))
    print('cross-arm accepted',short,n,found,flush=True)
if __name__=='__main__':audit(*sys.argv[1:])
