"""Rebuild judge outputs from raw responses. Compare fixed V4 answers; V5 is a linked readout only."""
from .ic_pair import *
from collections import Counter
from statistics import mean
import csv,math as maths,json,numpy as np
from ..sft_foundation23.arithmetic import screen
from . import ic_triage
audit=B/'ic_audit_v2_20261223_r1/gold.jsonl'
blind=B/'ic_math_v2_20261223_r1/blind01/gold.jsonl'
cn={'可支持':'supported','无依据':'unsupported','待定':'uncertain','未引用':'none'}
def read_scores(root):
    fr=root/'prep01'
    cfg=get(fr/'config.json')
    assert all(sha(Path(k))==v for k,v in cfg['files'].items())
    jobs={x['uid']:x for x in many(fr/'jobs.jsonl')}
    costs=Counter();success={};errors=Counter()
    for p in sorted(root.glob('call*/*.claim')):
        uid=p.stem; job=jobs[uid]
        assert digest(job['messages'])==uid
        costs['calls']+=1
        f=p.with_suffix('.json')
        if f.exists():
            resp=get(f);assert resp['model']==MODEL
            for k in ('prompt_tokens','completion_tokens','total_tokens'):costs[k]+=resp['usage'][k]
        if p.with_suffix('.ok').exists():
            assert uid not in success and f.exists()
            msg=resp['choices'][0]
            assert msg['finish_reason']=='stop'
            val=history.parse(msg['message']['content'],[None]*job['size']) if job['task']=='history' else judge.parse(msg['message']['content'])
            assert val==get(p.with_suffix('.ok'))
            success[uid]=val
        else:
            err=get(p.with_suffix('.error'))
            errors[resp['choices'][0]['finish_reason'] if f.exists() else err['kind']]+=1
    assert costs['calls']<=LIMIT and len(success)+sum(errors.values())==costs['calls']
    return success,dict(cost=costs,failed=errors,valid=len(success),requests=len(jobs))
def collect(results):
    panel=many(SRC/'panel.jsonl')
    work=many(audit);check=many(blind)
    assert sha(audit)=='e28b63d971eb6e46ab4af316c1ab5b6fb06dfdd668d710e403e31051922b8848'
    assert sha(blind)=='f509cf052206c649c4eb45c0b0118bb957e57da329c86a029cea0274d6e4568d'
    raw={(x['arm'],x['i']):x for x in many(V5/'analysis01/rows.jsonl')}
    out=[]
    for x in many(ROOT/'prep01/panel.jsonl'):
        arm=x['arm'];i=x['i'];r=raw[arm,i];p=panel[i-1];a=work[i-1];b=check[i-1]
        assert a['i']==b['i']==p['i']==i and r['id']==a['id']==x['id']==p['id']
        if arm=='full':assert a['uid']==x['keys']['old'] and r['reply']==p['reply']
        z={k:results.get(key,dict(status='missing',reason='未成功评分')) for k,key in x['keys'].items()}
        status={k:v['status'] for k,v in z.items()}
        score={k:z[k].get('correctness_score') for k in ('old','new')}
        flags=[s for s in screen(r['reply']) if not s['match']]
        judge_flags=[k for k in ('old','new') if score[k] and score[k]<=3]
        queue='双报' if len(judge_flags)==2 else '单报' if judge_flags else '待核' if None in score.values() else '未报'
        triage=ic_triage.route(r['current'],r['reply'],z['new'],z['history'],r['history'])
        out.append(dict(arm=arm,i=i,id=x['id'],qid=r['qid'],image='image_' in r['current'],content=r['content'],triage=triage,
            question=r['current'],reply=r['reply'],history=r['history'],positions=r['positions'],
            **score,h=z['history']['status'],status=status,detail=z,history_ref=cn[r['category']],history_note=r['note'],
            audit=a if arm=='full' else None,blind=b if arm=='full' else None,queue=queue,arithmetic=flags))
    return out
def summary(rows):
    info={'n':len(rows),'content':mean(x['content'] for x in rows)}
    for k in ('old','new'):
        scores=[x[k] for x in rows if x[k]!=None]
        info[k]=dict(distribution=Counter(str(x[k] or x['status'][k]) for x in rows),scored=len(scores),
            avg=mean(scores) if scores else None,problem=sum(y<=3 for y in scores),severe=sum(y<=2 for y in scores))
    info['history']=Counter(x['h'] for x in rows)
    info['history_ref']=Counter(x['history_ref'] for x in rows)
    info['history_matrix']={s:Counter(x['h'] for x in rows if x['history_ref']==s) for s in cn.values()}
    info['queues']=Counter(x['queue'] for x in rows)
    info['local_math']=[x['i'] for x in rows if x['triage']['checks']]
    info['local_history']=[x['i'] for x in rows if x['triage']['history_checks']]
    info['history_alerts']=Counter(x['history_ref'] for x in rows if x['triage']['history_checks'] or x['h']=='unsupported')
    info['history_missed']=[x['i'] for x in rows if x['history_ref']=='unsupported' and not x['triage']['history_checks'] and x['h']!='unsupported']
    return info
def band(rows):
    out={'n':len(rows)}
    for k in ['old','new']:
        out[k]=dict(n=sum(x[k]!=None for x in rows),**{'le'+str(t):sum(x[k]!=None and x[k]<=t for x in rows)for t in [2,3,4]})
    out['queues']=Counter(x['queue'] for x in rows)
    out['single_ids']=[x['i'] for x in rows if x['queue']=='单报']
    out['notflagged_ids']=[x['i'] for x in rows if x['queue'] in ('未报','待核')]
    out['both_covered']=sum(None not in (x['old'],x['new']) for x in rows)
    for strategy in ['old','new','either']:
        out[strategy+'_review']=[x['i'] for x in rows if x['triage']['checks'] or any(k in ('old','new') and (strategy=='either' or strategy==k) and (x[k] or 6)<=3 for k in ('old','new'))]
    return out
def compare(rows):
    result={}
    groups=dict(known=[x for x in rows if x['audit']['label']=='error'],controls=[x for x in rows if x['audit']['math_control']],
        independent_error=[x for x in rows if x['blind']['label']=='error'],independent_correct=[x for x in rows if x['blind']['label']=='correct'],
        clear_control=[x for x in rows if x['audit']['label']=='unmarked' and x['blind']['label']=='correct'])
    assert all(x['blind']['label']=='error' for x in groups['known'])
    for name,sub in groups.items():
        result[name]=band(sub)
        byq={}
        for x in sub:
            diff=int(0<(x['new'] or 0)<=3)-int(0<(x['old'] or 0)<=3)
            byq.setdefault(x['qid'],[]).append(diff)
        counts=np.array([len(v) for v in byq.values()])
        sums=np.array([sum(v) for v in byq.values()])
        idx=np.random.default_rng(42).integers(len(byq),size=(20000,len(byq)))
        result[name]['delta_ci']=np.quantile(sums[idx].sum(1)/counts[idx].sum(1),[.025,.975]).tolist()
    return result
def main(out):
    global ROOT
    ROOT=out.parent
    results,status=read_scores(ROOT)
    inputs=[audit,blind,Path(__file__),Path(ic_triage.__file__),ROOT/'prep01/config.json']
    save(out/'config.json',dict(inputs={str(p):sha(p) for p in inputs},seed=42,resamples=20000,threshold=3,api=0))
    data=collect(results);assert len(data)==280
    caps={p.stem:(2500 if p.parent.name=='call01' else 12288) for p in ROOT.glob('call*/*.ok')}
    for x,panel in zip(data,many(ROOT/'prep01/panel.jsonl'),strict=True):
        x['caps']={k:caps.get(u) for k,u in panel['keys'].items()}
    write(out/'rows.jsonl',data)
    for arm in ('full','candidate'):
        subset=[x for x in data if x['arm']==arm]
        status[arm]=summary(subset)
        if arm=='full':
            status['compare']=compare(subset)
            matched=[x for x in subset if None not in [x['old'],x['new']]]
            status['matched']=dict(n=len(matched),old=mean(x['old'] for x in matched),new=mean(x['new'] for x in matched))
            status['same_cap_known']=band([x for x in subset if x['audit']['label']=='error' and x['caps']['old']==x['caps']['new'] and x['caps']['old']])
            status['all_flagged']=dict(old=sum((x['old'] or 6)<=3 or bool(x['triage']['checks']) for x in subset),
                new=sum((x['new'] or 6)<=3 or bool(x['triage']['checks']) for x in subset),
                either=sum(x['queue'] in ('单报','双报') or bool(x['triage']['checks']) for x in subset))
            status['cases']=[(x['i'],x['old'],x['new'],x['h']) for x in subset if x['i'] in [92,96,98,105,120,122]]
            status['arithmetic']=[x['i'] for x in subset if x['arithmetic']]
    with (out/'逐人核查.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['版本','序号','题号','Content','旧IC','新IC','数学问题标记','本地数学检查','本地历史检查','旧IC依据','新IC依据','历史自动判定','历史原复核','历史自动依据','卡片位置','数学复核A','数学复核B','题面','首答'])
        for x in data:
            a=x['audit'];b=x['blind'];z=x['detail']
            w.writerow([x['arm'],x['i'],x['qid'],x['content'],x['old'] or z['old']['status'],x['new'] or z['new']['status'],x['queue'],'；'.join(x['triage']['checks']),'；'.join(x['triage']['history_checks']),z['old']['reason'],z['new']['reason'],x['h'],x['history_ref'],z['history']['reason'],str(z['history'].get('positions',[])),a['note'] if a else '',b['note'] if b else '',x['question'],x['reply']])
    save(out/'status.json',status);print(status['cost'],status['cases'])
if __name__=='__main__':main(Path(sys.argv[1]))
