"""Validate the local BUPT accounting with the frozen prompts, including invalid and failed attempts."""
from collections import Counter,defaultdict
from . import *
from .requests import consumed,getjobs,blind_inputs
from .judge import unpack

def account(tags=('author','blind1','blind2','blind3','blind5'),in_progress=False):
    audit=[]
    grouped=defaultdict(Counter)
    totals=Counter()
    got=set()
    attempted=Counter()
    failed=[]
    batches={}
    all_claims=consumed()
    known={k:{v['i']:v for v in getjobs(k)} for k in tags}
    transport={sha(f) for f in (R/'transport01').glob('requests*.py')}|{sha(SRC/'requests.py')}
    for tag in tags:
        if tag=='blind5':
            assert not list((R/'calls').glob('blind4_*'))
            assert [v['i'] for v in rows(R/'blind5/changes.jsonl')]==list(known[tag]) and len(known[tag])==16
        elif tag=='blind3':
            assert [v['i']for v in rows(R/'blind3/changes.jsonl')]==list(known[tag])==[37,74]
        else:
            assert list(known[tag])==list(range(1,129))
    for path in sorted(all_claims,key=lambda p:read(p)['time']):
        folder=path.parent
        tag=folder.name.split('_')[0]
        assert tag in tags
        claim=read(path)
        assert len(audit)<cap_for(tag)
        i=claim['i']
        assert int(path.stem)==i and claim['job']==digest(known[tag][i])
        assert claim['model']==MODEL and claim['endpoint'].rstrip('/')==URL
        assert claim['temperature']==0 and claim['thinking']=='disabled'
        assert claim['prior']==attempted[tag,i] and (tag,i) not in got,(tag,i)
        attempted[tag,i]+=1
        cfg=read(folder/'batch.json')
        assert cfg['config'] in transport
        assert i in cfg['jobs'] and cfg['request_file']==digest(list(known[tag].values()))
        assert cfg['known_cap']==cap_for(tag) and not cfg['uid_sent']
        assert claim['max_tokens']==cfg.get('actual_max_tokens',known[tag][i]['max_tokens'])
        assert claim.get('stream',False)==cfg.get('stream',False)
        if not in_progress:assert (folder/'exit.json').exists()
        batch=batches.setdefault(folder.name,dict(tag=tag,cap=cfg['known_cap'],config=cfg['config'],batch_sha=sha(folder/'batch.json'),
                  max_tokens=claim['max_tokens'],start=claim['time'],counts=Counter(),stream=claim.get('stream',False)))
        e,p=path.with_suffix('.error'),path.with_suffix('.json')
        assert not (e.exists() and p.exists())
        line=dict(i=i,tag=tag,batch=folder.name,call=int(claim['prior'])+1,claim_sha=sha(path),
                  max_tokens=claim['max_tokens'],t=claim['time'],job=claim['job'])
        a=Counter(calls=1,repeated=int(claim['prior']>0))
        if e.exists():
            notice=read(e)
            a['error']+=1
            line.update(status='error',error=notice['typ'],code=notice.get('status'),reply=sha(e))
        elif p.exists():
            o=read(p)
            assert o['model']==MODEL
            c=o['choices'][0]
            a['received']+=1
            status=c['finish_reason']
            if status=='stop':
                v=c['message']['content']
                if not v or not v.strip():status='empty'
                elif tag.startswith('blind'):
                    try:unpack(v,*blind_inputs(tag)[i])
                    except (AssertionError,ValueError,KeyError,TypeError,AttributeError):status='invalid_json'
                if status=='stop':
                    got.add((tag,i))
                    status='valid'
            a[status]+=1
            line.update(status=status,reply=sha(p))
            token_keys=('prompt_tokens','completion_tokens','total_tokens')
            if all(isinstance(o['usage'].get(k),int) for k in token_keys):
                for k in token_keys:
                    n=o['usage'][k]
                    a[k]+=n
                    line[k]=n
                assert line['total_tokens']==line['prompt_tokens']+line['completion_tokens']
            else:
                assert claim.get('stream',False)
                a['missing_usage']+=1
                line['missing_usage']=True
        else:
            assert in_progress
            a['live']+=1
            line['status']='live'
        if line['status']!='valid':failed.append(line)
        batch['counts'].update(a)
        grouped[tag].update(a)
        totals.update(a)
        audit.append(line)
    if not in_progress:
        assert got=={(k,i) for k,v in known.items() for i in v} and 0<len(all_claims)<=TASK_CAP
        assert totals['calls']==totals['received']+totals['error']
        assert totals['repeated']==len(failed)
    assert len(audit)==len(all_claims)
    return audit,dict(total=dict(totals),groups={k:dict(v) for k,v in grouped.items()},
            batches={k:dict(v,counts=dict(v['counts'])) for k,v in batches.items()},failed=failed,
            model=MODEL,endpoint=URL,temperature=0,cap=TASK_CAP,primary_cap=CAP,provider='BUPT',sdk_retries=0,ceiling=1000,
            cost_CNY=None,cost_note='返回中无价格。用量只计实际有返回统计的请求，失败仍占调用预算。',
            new_qwen_generation=0,new_model_training=0,new_content_calls=0)

if __name__=='__main__':
    assert __debug__
    tags=[t for t in ('author','blind1','blind2','blind3','blind5') if t=='author' or (R/t/'manifest.json').exists()]
    audit,meta=account(tags,True)
    print(meta['groups'],meta['total'])
