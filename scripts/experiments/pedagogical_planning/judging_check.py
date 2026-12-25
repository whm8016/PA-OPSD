"""Independent Content replay, restricted to the prepared ledger. No HTTP or model."""
from .common import *
from .judging_gate import inspect
from unittest.mock import patch
import socket
def reject(*args,**kwargs):raise RuntimeError('offline only')
def index(data,jobs):
    d={}
    for t in data:
        k=t['slot']
        assert 1<=k<=len(jobs) and k not in d
        assert (t['id'],t['arm'])==(jobs[k-1]['id'],jobs[k-1]['arm'])
        d[k]=t
    return d
def optional(name):
    p=SLOTS/(name+'.jsonl')
    return rows(p) if p.exists() else []
def run(out,approval):
    locked=load(pin(approval));jobs,links,cfg=inspect(locked['source'])
    assert (cfg['cap'],cfg['retries'],cfg['thinking'],cfg['max_tokens'])==(420,0,'disabled',2500)
    assert locked['config']==sha(SLOTS/'config.json') and locked['jobs']==sha(SLOTS/'jobs.jsonl')
    assert load(SLOTS/'approved.json')=={k:locked[k] for k in ['config','auth','jobs','cap','retries']}
    assert sha(SLOTS/'official_content.py')==cfg['code']
    status=load(SLOTS/'status.json')
    exits={x.name:read(x/'exitcode').strip() for x in SLOTS.glob('run*') if x.is_dir()}
    assert status['status']=='done' and '0' in exits.values()
    if exits.get('run01')=='4294967295':
        pause=load(pin('decision_network01','before.json'))
        assert pause['failed']==pause['attempted'] and len(pause['failed'])==3
        assert pause['codes']=={'APIConnectionError':3}
        assert pause['prior']['pid']==load(SLOTS/'run01/pid.json')['pid']
        assert all(read(SLOTS/(name+'.jsonl')).splitlines()[:3] for name in ['failed','calls'])
        for name in ['failed.jsonl','calls.jsonl']:
            first=b''.join((SLOTS/name).read_bytes().splitlines(keepends=True)[:3])
            assert hashlib.sha256(first).hexdigest()==pause['files'][name]
    attempts=index([load(p) for p in sorted((SLOTS/'attempts').glob('*.json'))],jobs)
    assert all(load(SLOTS/'attempts'/('%03d.json'%n))==attempts[n] for n in attempts)
    calls=index(optional('calls'),jobs);good=index(optional('scores'),jobs);bad=index(optional('failed'),jobs)
    assert not set(good)&set(bad)
    expected={k for k,j in enumerate(jobs,1) if j['content'].strip()}
    assert set(attempts)==expected and len(attempts)==status['attempts']==locked['nominal']<=420
    assert set(calls)<=set(attempts) and (set(good)|set(bad))<=set(range(1,len(jobs)+1))
    assert len(set(x['response_id'] for x in calls.values() if x['status']==200))==sum(x['status']==200 for x in calls.values())
    sys.path.insert(0,str(BUNDLE/'upstream'))
    import compute_ai_tutor_eval_metrics as grader, openai_helper
    assert sha(Path(grader.__file__))==cfg['scorer'] and sha(Path(openai_helper.__file__))==cfg['helper']
    assert sha(BUNDLE/'gold.jsonl')==cfg['gold']
    gold={x['_key']:grader._norm_text(x['content']) for x in rows(BUNDLE/'gold.jsonl')}
    engine=grader.GradeConfig(cfg['model'],0,2500,1,False)
    data=[];tokens=Counter();http=Counter();models=Counter()
    with patch.object(socket.socket,'connect',reject),patch.object(socket,'create_connection',reject):
        for j,job in enumerate(jobs,1):
            a=calls.get(j);z=good.get(j)
            code=a.get('status') if a else None
            if a:http[str(code)]+=1
            if code==200:
                assert a['model']==cfg['model']
                models[a['model']]+=1
                if a.get('usage'):
                    for k in ('prompt_tokens','completion_tokens','total_tokens'):
                        tokens[k]+=a['usage'][k]
            error=None;sc=None
            if j not in expected or code==200:
                pred=grader._norm_text(job['content'])
                row=gold[job['id']]
                with patch.object(grader,'chat_completion_with_retry',return_value=(a or {}).get('raw')) as mock:
                    replay,why,err=grader._grade_content_with_gpt(engine,pred,row)
                    assert mock.call_count==int(bool(pred))
                    if pred:
                        arg=mock.call_args.kwargs
                        assert arg['max_retries']==1 and arg['model']==cfg['model'] and arg['temperature']==0
                        assert arg['messages'][1]['content']=='GOLD:\n'+row+'\n\nMODEL:\n'+pred+'\n'
                if z:
                    assert not err and replay==z['content_scores'] and why==z['reason']
                    assert set(replay)==set(FIELDS[:5]) and all(1<=x<=5 and type(x) is int for x in replay.values())
                    sc=replay
                else:
                    assert j in attempts and (replay is None or j not in bad)
                    error=(err or 'missing_result').split(':')[0]
            else:
                assert not z
                error=(a or {}).get('error','attempt_without_response')
            data.append(dict(slot=j,id=job['id'],arm=job['arm'],http=code,scores=sc,error=error,
                      ledger_error=bad.get(j,{}).get('failure'),attempted=j in attempts))
    assert len(data)==len(jobs) and sum(x['scores'] is not None for x in data)==len(good)
    dump(out/'samples.jsonl',data)
    files={p.name:sha(p) for p in SLOTS.glob('*.json*')}
    rec=dict(checked=True,approved=approval,n=140,unique=len(jobs),attempts=len(attempts),calls=len(calls),
         valid=len(good),missing=len(data)-len(good),failed=Counter(t['error'] for t in data if t['error']),
         http=http,model=models,endpoint=cfg['endpoint'],usage=tokens,usage_entries=sum(bool(x.get('usage')) for x in calls.values()),
         retries=0,upstream=cfg['upstream'],files=files,api=0,replayed=len(good),exits=exits)
    write(out/'verified.json',rec)
    print({k:v for k,v in rec.items() if k!='files'})
