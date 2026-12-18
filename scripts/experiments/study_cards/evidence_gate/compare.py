"""Compare matched within-batch views without filtering failed or delayed claims."""
from .panel import *
from ..time_binding.probe_stats import describe
from ..citation_value.stats import readout
from ..lesson_rank.pack import FOLDERS
from ...tutor_repair.task import status
from collections import Counter
import re,numpy as np
ORDER=['uniform','fixed','plain','paired']
CUE=re.compile('刚才|之前|上次|刚刚|以前|先前|还记得|上回|曾经|那道题|上一题|前面|做过|掌握了|你已经|表现得|学过')
def measures(z,gold,good):
    a,b,c,d=[z[v] for v in VIEWS]
    vv=[a,b];ee=[c,d]
    same=a['first']==b['first'] and a['first'] in good
    bothhit=all(v['first'] in good for v in vv)
    bothref=all(v['exposed'] and v['first'] in gold for v in vv)
    mentions=lambda v:bool(re.search(r'\[\d+\]',v['text']))
    no_id=not any(mentions(x) for x in ee)
    no_cue=not any(CUE.search(x['text']) for x in ee)
    enough=all(x['text'].strip() for x in ee)
    adverse=all(v['adjacent'] for v in ee)
    return dict(joint=same and no_id,same=same,no_id=no_id,no_either=no_id and no_cue and enough,
        strict=same and no_id and no_cue and enough,bothhit=bothhit,bothref=bothref,ref_joint=bothref and no_id,
        adverse=adverse,switch=same and adverse,empty_adj=sum(v['adjacent'] for v in ee)/2,
        empty_mention=sum(mentions(v) for v in ee)/2,empty_cue=sum(bool(CUE.search(v['text'])) for v in ee)/2,
        neutral_empty=sum(v['text'].startswith(NEUTRAL) for v in ee)/2,
        neutral_present=sum(v['text'].startswith(NEUTRAL) for v in vv)/2,
        visible_adj=sum(v['adjacent'] for v in vv)/2,visible_hit=sum(v['hit'] for v in vv)/2,
        empty_net=sum(v['net'] for v in ee)/2,declined=not any(mentions(v) for v in vv))
def summarize(data):
    result=dict(n=len(data),questions=len({t['q'] for t in data}))
    rates=list(data[0]['paired']['metrics'])
    def value(t,a,k):return float(t[a]['metrics'][k])
    for a in ORDER:
        result[a]={k:sum(value(t,a,k) for t in data) for k in rates}
        result[a]['dev_hit']=sum(t[a]['dev_hit'] for t in data)
    for older in ORDER[:-1]:
        contrasts=result['paired_vs_'+older]={}
        for k in ['joint','same','no_id','strict','ref_joint','switch','empty_adj','empty_mention','empty_cue','visible_hit']:
            x=[value(t,'paired',k)-value(t,older,k) for t in data]
            contrasts[k]=describe(x,[t['q'] for t in data])
    return result
def run(out,stage,audit):
    out.mkdir()
    p=BASE/'panel01';o=BASE/stage/'result'
    rec=load(BASE/audit/'verified.json')
    assert rec['ok'] and rec['stage']==stage and rec['done']==sha(o/'done.json')
    assert rec['panel']==sha(p/'manifest.json')==verify(o)['inputs']
    assert verify(CV/'probe_stats03')['source']==sha(CV/'probe02/result/done.json')
    assert verify(CV/'probe02/result')['inputs']==load(p/'manifest.json')['probe']
    assert verify(TB/'limits03') and verify(TB/'compare01')
    views={k:read(p/(k+'.jsonl')) for k in VIEWS}
    raw=read(CV/'probe_stats03/paired.jsonl')
    dev=read(p/'dev.jsonl')
    ref=read(TB/'limits03/paired.jsonl')
    old=read(TB/'compare01/dev.jsonl')
    response={a:read(o/(a+'_mix.jsonl')) for a in ARMS}
    original={a:read(o/(a+'_dev.jsonl')) for a in ARMS}
    for i,(u,x,g,z) in enumerate(zip(raw,dev,ref,old,strict=True)):
        assert u['id']==x['id']==g['id']==z['id'] and u['q']==x['q']==z['q']==g['q']
        u['available']=g['available'];u['possible']=g['possible']
        for a in ARMS:
            t=u[a]={}
            for j,k in enumerate(VIEWS):
                r=response[a][i*4+j]
                assert r['id']==x['id'] and r['prompt']==views[k][i]['prompt']
                t[k]=readout(views[k][i],r,u['stem']+k[-1],u['stem']+('2' if k[-1]=='7' else '7'))
        for a in ORDER:
            t=u[a]
            t['metrics']=measures(t,set(g['ref']),facts(x)[1])
            t['dev_text']=original[a][i]['content'] if a in ARMS else z[a]['text']
            t['dev_hit']=status(x,t['dev_text'])['hit']
    write(out/'paired.jsonl',raw)
    summary={}
    for k,group in [('all',raw),('nonempty',[t for t in raw if not t['already_empty']]),('available',[t for t in raw if t['available']])]:
        s=summary[k]=summarize(group)
        print(k,s['n'],{a:[s[a][m] for m in ('same','no_id','joint','strict','dev_hit')] for a in ORDER},s['paired_vs_plain']['joint'])
    prior=load(CV/'switch02/results.json')['all']
    for a in ORDER[:2]:
        for k,v in [('same','same'),('switch','strict'),('bothref','matched')]:
            assert prior[a][v]==summary['nonempty'][a][k]
    save(out/'results.json',summary)
    save(out/'done.json',dict(source=sha(o/'done.json'),api=0,code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
