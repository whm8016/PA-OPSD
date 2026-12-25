"""Offline recomputation of literal equalities. All detections are review flags."""
from collections import Counter,defaultdict
from .v3_input import Path,sys,get,sha,many,write,save,pack
from .v3_metrics import tab
from ..sft_foundation23 import arithmetic

def verify(out,tr,training,cal,pair,audit):
    f=tr/'rows.jsonl';p=training/'targets.jsonl';c=cal/'audit.jsonl';e=pair/'rows.jsonl';a=audit/'whole.jsonl'
    assert sha(f)==get(tr/'status.json')['rows']
    assert sha(p)==get(audit/'status.json')['inputs'][str(p)]
    for v in [c,e]:assert sha(v)==get(v.parent/'summary.json')['files'][v.name]
    old={(t['arm'],t['i']):t['corrected'] for t in many(a)}
    assert len(old)==1260
    data=[(t['arm'][0]+str(t['epoch']),t['i'],t['reply'],t['qid'],t['content'])for t in many(f)]
    data.extend(('train_'+k,t['i'],t[k],None,None)for k in ['old','clean']for t in many(p))
    score={('c1',t['i']):t for t in many(c)if t['arm']=='cal'}
    score.update({(t['arm'][0]+'4',t['i']):t for t in many(e)})
    assert len(score)==420 and len(data)==1960==len({(k,i) for k,i,*_ in data})
    by=defaultdict(Counter)
    errors=[];rows=[];repeated=[]
    for k,i,text,qid,content in data:
        case=f'{k}-{i}'
        counts=by[k]
        details=arithmetic.screen(text)
        if k in ('r4','c4','c1','train_old','train_clean'):
            assert old[{'r4':'raw','c4':'clean','c1':'cal'}.get(k,k),i]==details
        rec=score.get((k,i))
        judged=rec.get('m') if rec else None
        if rec:assert rec['reply']==text and rec['qid']==qid
        state=('未安排' if not rec or 'm'not in rec['keys']else '请求失败' if not judged else judged['status'])
        sc=judged['score'] if judged else None
        alert=judged['alert'] if judged else None
        mismatch=[v for v in details if not v['match']]
        counts.update(n=1,any=bool(details),equalities=len(details),alerts=bool(mismatch),failed_equalities=len(mismatch))
        t=dict(key=case,reply=text,qid=qid,content=content,examples=details,mismatches=mismatch,math=state,ic=sc,alert=alert)
        rows.append(t)
        checks=judged['result']['checks']if judged else []
        for v in mismatch:
            errors.append(dict(代码=case,当前题号=qid,原式规范化=v['expr'],实算=v['expected'],官方Content=content,
                专项状态=state,数学IC=sc,首答有数学告警=alert,原文=text,裁判记录=checks))
        if qid==3816 and k in ('r4','c4'):
            repeated.append(dict(代码=case,题目=rec['current'],官方Content=content,专项状态=state,数学IC=sc,
                初筛=rec['local']['m'],初筛说明=rec['local']['note'],复算=details,首答=text,裁判记录=checks))
    assert len(repeated)==16 and len({r['题目'].split('时间:')[0]for r in repeated})==1
    write(out/'rows.jsonl',rows)
    tab(out/'errors.csv',errors)
    tab(out/'question3816.csv',repeated)
    off={t['key']:t for t in rows if t['mismatches']}
    def brief(seq):
        return dict(items=len(seq),equations=sum(len(r['examples'])for r in seq),
           replies_with_equation=sum(bool(r['examples'])for r in seq),
           wrong_equalities=sum(len(r['mismatches'])for r in seq),flagged=sum(bool(r['mismatches'])for r in seq))
    stats=dict(by=by,development=brief(rows[:1120]),train=brief(rows[1120:]),
       codes={key:[r['ic'],r['math'],r['alert']]for key,r in off.items()},api=0,code=sha(Path(__file__)),
       inputs={str(x):sha(x) for x in [f,p,c,e,a,Path(arithmetic.__file__)]},
       files={v.name:sha(v)for v in out.iterdir()if v.suffix in ('.csv','.jsonl')})
    print(stats['development'],stats['train'],stats['codes'])
    save(out/'status.json',stats)
if __name__=='__main__':
    out=Path(sys.argv[1]);verify(out,*(out.parent/n for n in sys.argv[2:]))
