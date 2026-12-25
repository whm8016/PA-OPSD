"""Bind a pre-existing composite tutor to the official interface. No requests leave this host."""
from .common import *
from .endpoint import OFF,UPSTREAM,measure
from ..action_distillation.official import HASHES
import sys,os
def official():
    base=OFF/'official'
    assert os.environ['PYTHONHASHSEED']=='0'
    assert read(OFF/'manifest.json')['upstream']==UPSTREAM
    for k,h in HASHES.items():
        if k.startswith('upstream/'):assert sha(base/k)==h
    mod=base/'upstream';sys.path.insert(0,str(mod.resolve()))
    import eval_ai_tutor as ev
    assert Path(ev.__file__).resolve()==(mod/'eval_ai_tutor.py').resolve()
    def deny(**k):raise RuntimeError('No provider enabled')
    # The only completion backend at this entry is the local immutable tutor adapter.
    ev.chat_completion_with_retry=deny
    return ev
def verify_prompts(ev):
    base=OFF/'official';hashes=read(base/'prompt_hashes.json')
    inp=rows(base/'inputs.jsonl');qs=rows(base/'queries.jsonl')
    assert len(inp)==len(qs)==len(hashes)==140
    for r,q in zip(inp,qs,strict=True):
        i=ev._sample_key(r);assert i==r['_key']==q['_key']
        assert len(q['memory'])==3 and all(z.keys()=={'query'} for z in q['memory'])
        prompts=ev._build_prompts(r,q)
        assert hashstr(json.dumps(prompts,ensure_ascii=False))==hashes[i]
        yield r,q,hashes[i]
def typed(public):
    pre=public[1]['content']
    strategy=pre.split('\n教学策略：')[1].splitlines()[0]
    diag=pre.split('\n预测诊断：')[1].splitlines()[0]
    v=json.loads(pre.split('\n学情记录\n')[1].split('\n预测诊断：')[0])
    reason=f"相关历史共{v['相关作答数']}次，其中{v['正确数']}次作答正确。"
    # Literal observation summary. The system does not claim that this is the learned reason.
    if v['可引用历史']:
        facts=[]
        for a in v['可引用历史']:
            q=a.splitlines()[0];time=a.rsplit('时间: ',1)[-1].splitlines()[0];ok=a.rsplit('结果: ',1)[-1]
            assert ok in ('正确','错误')
            facts.append(q+' '+time+' '+ok)
        reason+='所选记录为'+'，'.join(facts)+'。'
    return dict(diagnosis=diag,strategy=strategy,reason=reason)
def run(out,deploy):
    ref=read(use(deploy,'info.json'));source=ref['source']
    e=official()
    docs=list(verify_prompts(e))
    src=rows(use(source,'public.jsonl'))
    h=BASE/'harness_release_20261216_r2/public.jsonl'
    assert sha(h)==read(use(source,'report.json'))['sources'][str(h)]
    release=rows(h)[140:];assert len(release)==len(src)==len(docs)
    cache=[]
    for x,r,(inp,q,h0) in zip(src,release,docs,strict=True):
        assert x['id']==r['id']==inp['_key']
        assert x['harness']==r['public']
        assert [m['id'] for m in r['memory']]==['Q1','Q2','Q3']
        y=typed(r['public'])
        assert y['diagnosis']==r['prediction']==x['prediction'] and e.strategy_MAP[y['diagnosis']]==y['strategy']
        cache.append(dict(id=x['id'],idx=x['idx'],u=x['u'],q=x['q'],prompt=h0,memory=r['memory'],**y))
    lines(out/'samples.jsonl',cache)
    write(out/'info.json',dict(deploy=deploy,source=source,prompt_hashes=sha(OFF/'official/prompt_hashes.json'),
             release=sha(h),n=len(cache),upstream=UPSTREAM,steps=0,api=0,adapter='Harness memory and external router, literal visible history summary, unchanged model Content'))
    print('Verified 140 official message hashes and actual Harness routes. API 0.')
