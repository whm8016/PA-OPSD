"""Standalone local explorer of the exact public history, predictions and audit trail."""
from .v3_input import Path,sys,get,many,save,sha,pack,date,card,RAW,V4
from .v3_calibrate import probe
from .v3_metrics import tab
from .v3_equation import sides
from collections import Counter
def compact(r,fields):
    return {k:r[k] for k in fields if k in r}
def build(out,cal,pair,bind,pr,recheck,track=None,changes=None,clock=None):
    if clock is None:clock=out.parent/'clock01'
    stamp=get(clock/'status.json')
    assert sha(clock/'details.jsonl')==stamp['files']['details.jsonl']
    assert sha(bind/'prefix.jsonl')==stamp['inputs'][str(bind/'prefix.jsonl')]
    times={t['key']:t for t in many(clock/'details.jsonl')}
    if track is None:
        track=out.parent/'trend01'
    if changes is None:
        changes=out.parent/'changes01'
    state=get(changes/'status.json')
    assert all(sha(changes/name)==h for name,h in state['hashes'].items())
    assert state['inputs'][str(track/'rows.jsonl')]==sha(track/'rows.jsonl')
    diffs={t['i']:t for t in many(changes/'changes.jsonl')}
    neg={t['key']:t for t in many(changes/'negative.jsonl')}
    template=Path(__file__).with_suffix('.html')
    group=get(pair/'summary.json')
    check=get(cal/'summary.json')
    for root,cfg in [(cal,check),(pair,group)]:
        assert all(sha(root/k)==v for k,v in cfg['files'].items())
    assert sha(bind/'prefix.jsonl')==get(bind/'status.json')['hashes']['prefix.jsonl']
    assert sha(pr/'probe.jsonl')==get(pr/'status.json')['hash']
    px={z['i']:z for z in many(bind/'prefix.jsonl')}
    answers={(t['arm'],t['i']):t for t in many(pair/'rows.jsonl')}
    audits=many(cal/'audit.jsonl')
    tests={t['i']:t for t in many(pr/'probe.jsonl')}
    assert sha(recheck/'second.jsonl')==get(recheck/'status.json')['out']
    extra={(t['arm'],t['i']):t for t in many(recheck/'second.jsonl')}
    probes=[]
    for r in audits:
        if r['arm']=='cal':answers['cal',r['i']]=r
        else:
            x=tests[r['i']]
            probes.append(dict(x,returned=r.get(x['task']),match=probe(r)))
    assert len(probes)==40 and len(answers)==420
    trend=get(track/'status.json')
    assert sha(track/'rows.jsonl')==trend['outputs']['rows.jsonl']
    history={(t['i'],t['arm'],t['epoch']):t for t in many(track/'rows.jsonl')}
    assert len(history)==1120
    data=[]
    for i in range(1,141):
        x=answers['cal',i]
        info=compact(x,['i','current','prediction','card','qid'])
        assert px[i]['id']==x['id'] and len(px[i]['prefix'])==199
        info['prefix']=px[i]['prefix']
        info['track']={}
        if i in diffs:info['change']=compact(diffs[i],['label','note'])
        for arm in ['raw','clean']:
            seq=[]
            for epoch in range(1,5):
                t=history[i,arm,epoch]
                v=compact(t,['epoch','reply','decision','reason','flag','notes','content','quote'])
                n=neg.get(t['key']);e=t['event']
                if n and n['matched']:
                    assert not v['flag'] and (e is None or e==n['event'])
                    v['reason']=n['reason']
                    e=n['event']
                if e:
                    p=e['pos']
                    assert e['text']==info['prefix'][p-1] and p in x['card']['原始历史位置']
                    v.update(pos=p,occurrences=e['occurrences'])
                seq.append(v)
            assert seq[-1]['reply']==answers[arm,i]['reply']
            assert seq[-1]['flag']==answers[arm,i]['local']['outcome_literal']
            if arm=='clean':assert seq[0]['reply']==x['reply']
            info['track'][arm]=seq
        info['gap']=[(date(x['current'])-date(t)).total_seconds() for t in info['prefix']]
        for a in ['cal','raw','clean']:
            z=answers[a,i]
            assert z['card']==x['card'] and z['current']==x['current']
            fields=['reply','n','history_ref','note','old','v2','history2','old_same','content','history_util','h','m','cues','metrics']
            v=compact(z,fields)
            v['side_checks']=sides(z['reply'])
            if a=='cal':
                v['audit']=compact(z['audit'],['label','math_control','note'])
            else:
                v['local']=compact(z['local'],['note','h','link','m','positions','special','outcome','outcome_literal','time',
                                               'opportunity','old_relevance','wrong_candidate','outside','leak','step'])
                if v['local']['time']['type']=='history':
                    time=times[a[0]+'4-'+str(i)]
                    assert z['reply']==time['reply'] and time['full_times']
                    v['times']=[compact(e,['pos','gap','visible'])for e in time['records']]
                    assert all(e['gap']==info['gap'][e['pos']-1] for e in v['times'])
                if (a,i) in extra:
                    v['recheck']=compact(extra[a,i],['h','m','positions','note'])
            info[a]=v
        data.append(info)
    counts={a:[trend['group'][a+str(j)]['alerts']for j in range(1,5)]for a in ('raw','clean')}
    src=dict(rows=data,probes=probes,trend=counts,summary={a:group['primary'][a]['counts'] for a in ['raw','clean']})
    raw=pack(src).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    assert all(s not in raw for s in ['"student_id":','"reasoning_content":','"api_key":','"arm":'])
    text=template.read_text(encoding='utf8')
    assert text.count('@@DATA@@')==1
    path=out/'逐条核验.html'
    path.write_text(text.replace('@@DATA@@',raw),encoding='utf8')
    status=dict(source=sha(Path(__file__)),template=sha(template),hash=sha(path),cal=sha(cal/'summary.json'),pair=sha(pair/'summary.json'),clock=sha(clock/'status.json'),
        input=sha(bind/'prefix.jsonl'),second=sha(recheck/'second.jsonl'),trend=sha(track/'status.json'),changes=sha(changes/'status.json'),
        rows=len(data),probes=len(probes),tracking=len(history),bytes=path.stat().st_size)
    save(out/'status.json',status);print(pack(status))
if __name__=='__main__':
    out=Path(sys.argv[1]);build(out,*(out.parent/n for n in sys.argv[2:]))
