"""Run LongTutor's actual parsing, retry and validation with the cached local composite tutor."""
from .common import *
from .contract import official,verify_prompts,typed
from .endpoint import UPSTREAM,measure,OFF
from .matrix import views
from collections import defaultdict
from pathlib import Path
def run(out,readout,contract,*fields):
    e=official()
    info=read(use(contract,'info.json'))
    dep=read(use(readout,'info.json'))
    assert info['upstream']==UPSTREAM and dep['deploy']==info['deploy']
    master={x['idx']:x for x in rows(use(info['deploy'],'public.jsonl'))}
    all0=rows(use(readout,'samples.jsonl'))
    panel=defaultdict(dict)
    for x in all0:
        if x['field'] not in fields:continue
        model=x['model']+'@'+x['field']
        assert x['idx'] not in panel[model]
        panel[model][x['idx']]=x
    assert panel
    cache=rows(use(contract,'samples.jsonl'));docs=list(verify_prompts(e))
    refs=rows(use(info['source'],'samples.jsonl'))
    labels=[v['gold'] for v in refs];outputs=[];meta={}
    for model,by in panel.items():
        assert sorted(by)==list(range(140))
        pred=[];calls=[];raw=[]
        cfg=e.RunConfig(input_path=OFF/'official/inputs.jsonl',tests_path=OFF/'official/queries.jsonl',
            output_path=out/(model+'.jsonl'),model=model,temperature=0.,max_completion_tokens=3000,
            limit=None,resume=False,debug=False,workers=2)
        for r,(orig,q,h) in zip(cache,docs,strict=True):
            i=r['idx'];y=by[i];view=master[i];a=y['field']
            assert h==r['prompt'] and orig['_key']==r['id']==y['id']==refs[i]['id']
            if a in 'DT':a='J' if view['aliases'][a]==view['aliases']['J'] else 'X'
            v=views(view)[a]
            assert y['input_hash']==hashstr(json.dumps(v['ids']))
            obj=dict(memory=r['memory'],**typed(v['messages']),content=y['contents'])
            assert obj['diagnosis']==y['prediction']
            if a not in 'RIF':assert all(obj[x]==r[x] for x in ('diagnosis','strategy','reason'))
            answer=json.dumps(obj,ensure_ascii=False)
            raw.append(dict(id=r['id'],model=model,text=answer,origin=y['origin']))
            def respond(messages,**kw):
                assert kw['model']==model and kw['temperature']==0
                assert messages==e.build_messages(*e._build_prompts(orig,q))
                calls.append((r['id'],h,hashstr(answer)))
                return answer
            e.chat_completion_with_retry=respond
            # An unhandled exception blocks publication. No omission or locally repaired JSON.
            reply=e.process_one_sample(cfg,orig,q)
            assert reply==dict(obj,_key=r['id']) and reply['content']==y['contents']
            pred.append(reply)
            outputs.append(dict(model=model,id=r['id'],u=r['u'],q=r['q'],i=i,diag=reply['diagnosis'],empty=not reply['content'].strip(),
                        reference=refs[i]['gold'],valid=True,content_sha=hashstr(reply['content'])))
        lines(cfg.output_path,pred);lines(out/(model+'.raw.jsonl'),raw)
        assert rows(cfg.output_path)==pred
        sc=measure(labels,[x['diagnosis'] for x in pred])
        meta[model]=dict(n=len(pred),local_calls=len(calls),retries=len(calls)-len(pred),empty=sum(not x['content'].strip() for x in pred),
                     score=sc,sha=sha(cfg.output_path),api=0)
        print(model,meta[model]['empty'],sc['macro'],sc['correct'])
    lines(out/'samples.jsonl',outputs)
    write(out/'report.json',dict(upstream=UPSTREAM,readout=readout,contract=contract,fields=fields,models=meta,
                   api=0,updates=0,content_scored=False,scope='本地已缓存系统接入上游原解析，诊断单项离线复核'))
