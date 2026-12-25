"""Freeze official Content-only inputs locally. This module implements no network transport or credentials."""
from .common import *
from .endpoint import OFF,UPSTREAM
from .contract import official
from collections import Counter
from unittest.mock import patch
import sys
import random
ARCH=BASE/'longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle'
GRADER='44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a'
HELPER='8e878d8d2e0a7c26f7a9863cbbc3ae7b5416ded55969d2e5a3b1f65f657878ce'
REFERENCE='9bcc08c3085372c139f58184d79e2d440e9f62220df8ff5393edbf1e39151e50'
MODEL='deepseek-v4-flash'
GATEWAY='https://myai.bupt.edu.cn/llm-gw/v1'
def source():
    manifest=read(ARCH/'manifest.json')
    assert manifest['upstream_commit']==UPSTREAM
    ev=official()
    for name,h in (('compute_ai_tutor_eval_metrics.py',GRADER),('openai_helper.py',HELPER)):
        for f in (OFF/'official/upstream',ARCH/'upstream'):
            assert sha(f/name)==h
    assert sha(ARCH/'gold.jsonl')==REFERENCE
    import compute_ai_tutor_eval_metrics as sc
    import openai_helper as helper
    assert Path(sc.__file__).resolve()==(OFF/'official/upstream/compute_ai_tutor_eval_metrics.py').resolve()
    assert Path(helper.__file__).resolve()==(OFF/'official/upstream/openai_helper.py').resolve()
    refs=rows(ARCH/'gold.jsonl')
    assert len(refs)==len(set(manifest['ids']))==140
    assert [v['_key'] for v in refs]==manifest['ids']
    assert [v['_key'] for v in rows(OFF/'official/inputs.jsonl')]==manifest['ids']
    assert all(sc._norm_text(x['content']) for x in refs)
    return sc,refs
def digest(messages):
    return hashstr(json.dumps(messages,ensure_ascii=False,sort_keys=True,separators=(',',':')))
def bind(sc,pred,gold):
    """Run the pinned function only up to the unconditionally intercepted, local provider boundary."""
    class StopHere(Exception):pass
    calls=[]
    def intercept(**kwargs):
        assert kwargs['model']==MODEL and kwargs['max_retries']==1 and kwargs['temperature']==0
        calls.append(kwargs['messages'])
        raise StopHere()
    with patch.object(sc,'chat_completion_with_retry',intercept):
        try:
            scored=sc._grade_content_with_gpt(sc.GradeConfig(MODEL,0,2500,1,False),pred,gold)
        except StopHere:
            assert len(calls)==1
            user=calls[0][-1]['content']
            assert user=='GOLD:\n'+gold+'\n\nMODEL:\n'+pred+'\n'
            return digest(calls[0])
    assert not pred and not calls and set(scored[0].values())=={1}
    return None

def run(out,validated,names):
    sc,refs=source()
    report=read(use(validated,'report.json'))
    assert report['upstream']==UPSTREAM and report['api']==0 and not report['content_scored']
    readout=report['readout']
    release=read(use(readout,'info.json'))
    bodies={(v['model']+'@'+v['field'],v['idx']):v for v in rows(use(readout,'samples.jsonl'))}
    targets=names.split(',');assert targets and len(targets)==len(set(targets))
    jobs=[];links=[];memo={};bound={}
    stamps=rows(use(validated,'samples.jsonl'))
    record={(x['model'],x['i']):x for x in stamps}
    assert len(record)==len(stamps)
    for name in targets:
        assert name in report['models'] and name.endswith(('@H','@J','@T','@D','@R','@F','@I','@A','@B'))
        f=use(validated,name+'.jsonl');bound[name]=sha(f)
        assert bound[name]==report['models'][name]['sha']
        for i,(p,t) in enumerate(zip(rows(f),refs,strict=True)):
            m=record[name,i];x=bodies[name,i]
            assert p['_key']==m['id']==x['id']==t['_key'] and m['valid']
            assert x['contents']==p['content'] and hashstr(p['content'])==m['content_sha']
            assert t['diagnosis']==m['reference'] and p['diagnosis']==m['diag']
            a=sc._norm_text(p['content']);b=sc._norm_text(t['content'])
            prompt_hash=bind(sc,a,b)
            ck=digest((t['_key'],b,a))
            if ck in memo:
                assert (memo[ck]['id'],memo[ck]['request'])==(p['_key'],prompt_hash)
            else:
                memo[ck]=dict(id=p['_key'],index=i,key=ck,request=prompt_hash,prediction=a,reference_sha=hashstr(b))
                jobs.append(memo[ck])
            links.append(dict(model=name,index=i,id=p['_key'],q=x['q'],cluster=x['cluster'],key=ck,request=prompt_hash,empty=not a))
    assert len(links)==140*len(targets)
    counts={k:len({v['key'] for v in links if v['model'].endswith('@'+k) and not v['empty']}) for k in sorted({x.split('@')[1] for x in targets})}
    random.Random(1218).shuffle(jobs)
    lines(out/'samples.jsonl',links);lines(out/'jobs.jsonl',jobs)
    meta=dict(tutor=validated,models=targets,outputs=bound,reference=REFERENCE,upstream=UPSTREAM,grader=GRADER,helper=HELPER,
        model=MODEL,gateway=GATEWAY,api=0,steps=0,authorized=False,scored=False,n=len(links),
        unique=len(jobs),by_field=counts,maximum=sum(bool(v['request']) for v in jobs),empty=sum(r['empty'] for r in links),
        jobs=sha(out/'jobs.jsonl'),links=sha(out/'samples.jsonl'),scope='Offline dry run only. No permission inherited from other studies.')
    write(out/'plan.json',meta)
    print('responses, distinct, possible calls, blanks, by input',meta['n'],meta['unique'],meta['maximum'],meta['empty'],counts)
