"""Verify paid calls against the pinned official parser and bind all six arms to the same 28 people."""
from .common import *
from . import budget as b
from .score import paired
from .judge_live import LEDGER
from types import SimpleNamespace as NS
from collections import defaultdict,Counter
from unittest.mock import patch
import socket
ORDER=('live-fixed','lesson-neutral','live-ce','fixed-ce','lesson-continue','lesson-live','continue-live','neutral-live')
def data(stage):
    d=ROOT/stage;state=read(d/'status.json')
    assert state['status'] in ('done','failed')
    assert all(sha(d/k)==h for k,h in state['files'].items())
    cfg=read(d/'config.json')
    assert cfg['module']=='judge_live' and not cfg['retries'] and cfg['api_limit']==b.CAP
    assert read(use(cfg['args'][0],'authorization.json'))==read(d/'authorization.json')
    def fetch(f):return rows(d/(f+'.jsonl')) if (d/(f+'.jsonl')).exists() else []
    att=fetch('attempts');assert len(att)==cfg['api']==state['api']
    return att,fetch('calls'),fetch('scores'),fetch('failures')
def audit(sc,jobs,stages):
    by={x['request']:x for x in jobs}
    assert read(LEDGER/'match.json')['requests']==list(by)
    earlier={};scores={};calls={};failures={}
    for stage in stages:
        att,rec,good,bad=data(stage)
        for a in att:
            uid=a['request']
            assert uid in by and uid not in earlier and a==read(LEDGER/(uid+'.claim'))
            assert a['run']==stage and a['slot']==by[uid]['slot']
            earlier[uid]=a
        for entries,bucket in [(rec,calls),(good,scores),(bad,failures)]:
            for z in entries:
                uid=z['request']
                assert uid not in bucket and all(z[k]==v for k,v in earlier[uid].items())
                bucket[uid]=z
    assert len(earlier)==len(list(LEDGER.glob('*.claim')))<=len(by)<=b.CAP
    assert set(earlier)==set(calls)==(set(scores)|set(failures)) and not set(scores)&set(failures)
    counted=Counter();models=Counter()
    for uid,x in calls.items():
        if x.get('status')==200:
            assert x['model']==b.deck.MODEL
            models[x['model']]+=1
            for k,v in (x['usage'] or {}).items():
                if type(v)==int:counted[k]+=v
            def replay(job,opts):
                assert job['request']==uid
                return NS(choices=[NS(message=NS(content=x['raw']))])
            v,reason,err=b.grade(sc,by[uid],replay)
            if uid in scores:
                assert (v,reason,err)==(scores[uid]['scores'],scores[uid]['reason'],None)
            else:assert err or v is None
        else:assert uid in failures
    summary=dict(attempted=len(calls),valid=len(scores),failed=len(failures),missing=len(by)-len(calls),
        models=dict(models),usage=dict(counted),retries=0,limit=b.CAP,stages=list(stages),
        codes=dict(Counter('http_'+str(x['status']) if 'status' in x else 'transport_'+str(x['transport']) for x in calls.values())))
    return scores,calls,summary
def collapse(items):
    valid=[x for x in items if x['scores'] is not None]
    totals={k:sum(x['scores'][k] for x in valid) for k in b.KEYS}
    n=len(valid)
    return dict(n=len(items),scored=n,failed=len(items)-n,questions=len({x['q'] for x in items}),
         sum=totals,average={k:u/n for k,u in totals.items()} if n else {},
         official_one_decimal={k:round(u/n,1) for k,u in totals.items()} if n else {})
def compare(group):
    vv=[];low=[];high=[]
    for l,r in group:
        assert all(l[k]==r[k] for k in ('index','id','cluster','q','stratum','input_hash'))
        ok=l['scores'] is not None and r['scores'] is not None
        if l['request']==r['request']:assert l['scores']==r['scores']
        if ok:
            t={'idx':l['index'],'q':l['q'],'cluster':l['cluster'],'stratum':l['stratum']}
            t.update({k:l['scores'][k]-r['scores'][k] for k in b.KEYS})
            vv.append(t)
        if l['request']==r['request']:
            low.append(0);high.append(0)
        else:
            def val(x,d):return x['scores']['overall_score'] if x['scores'] else d
            low.append(val(l,1)-val(r,5));high.append(val(l,5)-val(r,1))
    n=len(vv);scores=[x['overall_score'] for x in vv]
    return dict(total=len(group),n=n,failed=len(group)-n,gain=sum(x>0 for x in scores),
          loss=sum(x<0 for x in scores),tie=scores.count(0),points=sum(scores),
          by_person={k:sum(t[k] for t in vv)/n for k in b.KEYS} if n else {},
          range_full=[sum(z)/len(group) for z in (low,high)],
          by_q=paired(vv,b.KEYS) if n else {}),vv
def report(out,links,official,fee,stages,claims):
    local={(x['variant'],x['idx']):x for x in rows(use(claims,'samples.jsonl'))}
    full=[];panels=defaultdict(dict)
    for x in links:
        a=x['model'];k=x['request'];m=a.split('_42@')[0];i=x['index']
        p=local[a,i];assert p['id']==x['id'] and p['q']==x['q'] and p['input_hash']==x['input_hash']
        assert p['contents'].strip() or x['empty']
        s=official.get(k)
        val=({z:1 for z in b.KEYS} if x['empty'] else s['scores'] if s else None)
        obs=dict(**x,scores=val,reason=s['reason'] if s else None,body=p['contents'],
             math=p['tag'],finished=p['finished'],unsupported=p['unsupported'],quote=p['quote'],history=p['history'])
        full.append(obs);panels[m][i]=obs
    assert len(panels)==6 and len(full)==168 and all(len(t)==28 for t in panels.values())
    def bins(v):return dict(all=v,**{k:[x for x in v if x['stratum']==k] for k in b.TAKE})
    totals={};cross={}
    for model,g in panels.items():
        vv=list(g.values());totals[model]={k:collapse(v) for k,v in bins(vv).items()}
        cross[model]={}
        for name,pred in [('unsupported',lambda x:x['unsupported']),('cited',lambda x:x['history']),
            ('math',lambda x:x['finished'] if x['stratum']!='image' else None)]:
            cross[model][name]={str(k):collapse([x for x in vv if pred(x)==k]) for k in (0,1)}
    diffs={};records=[]
    for c in ORDER:
        a,d=c.split('-');by=panels[d];diffs[c]={}
        for tag,items in bins(list(panels[a].values())).items():
            sums,raw=compare([(x,by[x['index']]) for x in items])
            diffs[c][tag]=sums
            if tag=='all':records.extend(dict(group=c,**x) for x in raw)
    lines(out/'samples.jsonl',full);lines(out/'changes.jsonl',records)
    write(out/'summary.json',dict(totals=totals,deltas=diffs,cross=cross))
    write(out/'verified.json',dict(stages=list(stages),usage=fee,observations=len(full),unavailable=sum(t['scores'] is None for t in full),
          claims=claims,api=0,updates=0,plan=b.PLAN_HASH,upstream=b.deck.UPSTREAM,model=b.deck.MODEL,endpoint=b.deck.GATEWAY))
    print(fee)
    for k in totals:print(k,totals[k]['all']['scored'],[round(a,3) for a in totals[k]['all']['average'].values()])
    for c,d in diffs.items():
        v=d['all'];print(c,v['n'],v['gain'],v['tie'],v['loss'],v['points'],v['range_full'])
def run(out,claims,*stages):
    assert stages and len(set(stages))==len(stages)
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline only')):
        sc,links,tasks=b.materialize()
        official,calls,fee=audit(sc,tasks,stages)
        report(out,links,official,fee,stages,claims)
