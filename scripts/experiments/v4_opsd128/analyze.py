"""Offline integrity, replays, paired cluster estimates and per-answer export."""
import csv,sys,math,re,hashlib
from collections import Counter
from statistics import mean
from pathlib import Path
import numpy as np
from .score import verify_source
from ..sft_foundation23.common import *
from ..sft_foundation23.analysis import get_paths,compare,summary
from ..sft_foundation23.grade import FIELDS,deck,budget,token
from ..harness_forward140.reparse import parse
from ..opd_evolution_research.endpoint import measure
NAMES=dict(S='SFT420 第一轮',A='纯 SFT 续训',B='公开教师',C='数学提示',D='历史证据',E='完整 EPI-OPSD')
FIELDS_ALL=FIELDS+['overall_score','Content']
def sources(root,arm,score='grade01'):
    if arm=='S':return get_paths("v4_public")
    out=root/(score+'_'+arm)
    path=out/(arm+'.results.jsonl')
    assert read(out/(arm+'.verified.json'))['sha']==sha(path)
    gpu=read(out/'input.json')
    response=Path(gpu['input'])
    assert response.parent.parent.name.endswith('_gpu')
    job=response.parent.parent.name[:-4]
    assert verify_source(root,arm,job)==response and gpu['sha']==sha(response)
    return path,response
def raw_store(root,arm,rec):
    value=rec['result']
    if not value.get('scores') or not rec['key']:return root/'content01'
    slot=value['slot']
    # The old and the new A ledger have identical slot names. Require exact
    # result and request identity, even if the same answer occurs across runs.
    for folder in (root/'content01',V/'score01',R/'content01',O/'nightGrade01'):
        for p in (folder/'calls').glob(slot+'.*.score'):
            if read(p)==value and read(p.with_suffix('.claim'))['key']==rec['key']:return folder
    raise ValueError((arm,rec['id'],slot,'missing archived response'))
def train_stats(path):
    steps=rows(path/'steps.jsonl')
    trace=rows(path/'rollouts.jsonl')
    assert len(steps)==32 and len(trace)==128
    receipt=read(path.parent/'verified.json')
    assert receipt['ce_tokens']==21153 and receipt['steps']==32
    assert all(0<s['grad']<math.inf and s['lr']==5e-5 for s in steps)
    assert all(x['ce_weight']==(1. if receipt['arm']=='A' else .5) and x['kl_weight']==1-x['ce_weight'] for x in trace)
    vals=[x['kl'] for x in trace if x['kl'] is not None]
    # First-step equality produces tiny floating-point noise even when KL is zero.
    valid=[x for x in trace[4:] if x['kl'] is not None and x['kl_expected_norm']>x['kl_floor']]
    if receipt['arm']!='A':
        assert len(vals)==128 and len(valid)>0
        if receipt['arm']=='B':assert vals[:4]==[0.]*4
    return dict(steps=len(steps),fit=len(trace),modules=receipt['modules'],ce_tokens=receipt['ce_tokens'],
        kl_tokens=receipt['kl_tokens'],train_truncated=receipt['training_truncated'],adapter=receipt['adapter'],
        first=receipt['step1'],initial=receipt['init'],final=receipt['final'],frozen=receipt['teacher_unchanged'],
        mean_ce=mean(x['ce'] for x in trace),first_kl=vals[:4],mean_kl=mean(vals) if vals else None,
        later_kl=mean(vals[4:]) if vals else None,later_signal_people=len(valid),later_n=len(vals[4:]),
        min_gradient=receipt['grad_min'],min_delta=receipt['delta_min'],max_gradient=max(s['grad'] for s in steps),
        peak=receipt['peak'],seconds=receipt['seconds'])
def inputs():
    dev=rows(V/'pack01/v4/dev.jsonl')
    g=gold()
    qs=[x['public'][1]['content'].splitlines()[1] for x in dev]
    assert len(dev)==len(set(x['id'] for x in dev))==140 and len(set(qs))==92
    diag=measure([g[x['id']]['diagnosis'] for x in dev],[x['prediction'] for x in dev])
    assert diag['correct']==111 and abs(diag['macro']-.722683)<1e-5
    return dev,g,qs,diag

def analyze(out,arms,versions):
    root=out.parent
    assert arms[0]=='S' and len(set(arms))==len(arms) and set(arms)<=set(NAMES)
    dev,g,qs,diag=inputs()
    sc,_=deck.source()
    spec=read(R/'content01/config.json')
    assert spec['commit']==deck.UPSTREAM and spec['model']==deck.MODEL
    baseline=rows(get_paths('v4_public')[1])
    records={};arrays={};meta={};sources_seen={};replays=[];scores={};enriched=[];training={}
    for arm in arms:
        path,answers=sources(root,arm,versions.get(arm,'grade01'))
        if arm!='S':
            training[arm]=train_stats(answers.parent)
        raw=rows(answers)
        marks=rows(path)
        assert len(raw)==len(marks)==140
        vals=[]
        for i,(x,z,y,base) in enumerate(zip(dev,marks,raw,baseline,strict=True),1):
            assert x['id']==z['id']==y['id']==base['id'] and y['prediction']==base['prediction']==x['prediction']
            assert y['prompt']==base['prompt']==prompt(x['public'])
            assert y['content']==engine().decode(y['tokens'],skip_special_tokens=True)
            assert len(y['tokens'])<=384 and (len(y['tokens'])==384 or y['tokens'][-1] in EOS)
            assert z['pred']==sc._norm_text(y['content']) and z['gold']==sc._norm_text(g[y['id']]['content'])
            loc=raw_store(root,arm,z)
            if loc not in sources_seen:
                cfg=read(loc/'config.json')
                assert all(cfg[k]==spec[k] for k in ('commit','sha','helper','model','gold','url','temperature','max_tokens'))
                sources_seen[loc]=True
            trace=parse(sc,z,scores,loc)
            replays.append(dict(arm=arm,i=i,key=z['key'],source=trace))
            if trace:
                s=z['result']['scores']
                assert all(1<=s[k]<=5 for k in FIELDS_ALL[:-1])
                val=[s[k] for k in FIELDS_ALL[:-1]]+[mean(s[k] for k in FIELDS)]
            else:
                val=[None]*6
            vals.append(val)
            enriched.append(dict(arm=arm,i=i,id=y['id'],current=qs[i-1],prediction=y['prediction'],length=len(y['tokens']),
                            eos=y['tokens'][-1] in EOS,text=y['content'],scores=val,reason=z['result'].get('reason')))
        a=arrays[arm]=np.asarray(vals,dtype=float)
        report=summary(a,raw)
        records[arm]={**report,'eos':len(raw)-report['no_eos'],'source':str(answers),'answers_sha':sha(answers),'score_file':str(path),'scores_sha':sha(path)}
        print(arm,report['mean'],report['graded'],report['empty'],report['no_eos'],flush=True)
    assert abs(records['S']['mean'][-1]-2.8946428571428573)<1e-10
    if len(training)>1:
        start={x['initial'] for x in training.values()}
        assert len(start)==1 and len(set(x['final'] for x in training.values()))==len(training)
        first=None
        for arm in training:
            if arm=='A':continue
            trace=rows(Path(records[arm]['source']).parent/'rollouts.jsonl')
            x=[(r['id'],r['prompt'],r['gold'],r['tokens'],r['ce']) for r in trace[:4]]
            if first is None:first=x
            else:assert x==first
    pairs={}
    for arm in arms:
        for ref in 'SABCDE'.split(arm)[0]:
            if ref==arm or ref not in arms:continue
            if any(records[x]['graded']!=140 for x in (arm,ref)):continue
            pairs[arm+'-'+ref]=compare(arrays[arm],arrays[ref],qs,np.ones(140,dtype=bool))
    complete=sum(records[k]['graded']==140 for k in arms)
    assert len(pairs)==complete*(complete-1)//2
    c=root/'content01/calls'
    if c.exists():
        attempts,retries=budget(c)
        assert attempts<=735 and retries<=35
        usage=token(c)
    else:attempts=retries=0;usage={}
    save(out/'responses.jsonl',enriched); save(out/'replay.jsonl',replays)
    with (out/'配对首答.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['组别','开发行','当前题','学员与作答键','外置预测','生成词元','自然结束','历史利用','策略匹配','连贯性','易懂性','独立总体','Content','首答'])
        for x in enriched:w.writerow([x['arm'],x['i'],x['current'],x['id'],x['prediction'],x['length'],x['eos'],*x['scores'],x['text']])
    result=dict(arms=arms,group=records,paired=pairs,training=training,diagnosis=diag,n=140,clusters=92,seed=42,bootstrap=20000,
            roster=sha(V/'pack01/v4/dev.jsonl'),response_file=sha(out/'responses.jsonl'),versions=versions,
            official=deck.UPSTREAM,model=spec['model'],gateway=spec['url'],api_added=0,attempts=attempts,retries=retries,
            known_usage=usage,checks=len(replays),unique=len(scores),code=sha(Path(__file__)))
    dump(out/'verified.json',result)
    return result
if __name__=='__main__':analyze(Path(sys.argv[1]),sys.argv[2],dict(a.split('=') for a in sys.argv[3:]))
