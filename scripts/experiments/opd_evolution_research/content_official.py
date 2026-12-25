"""Replay cached Content responses using unmodified upstream main. No non-content semantic grades."""
from .common import *
from . import budget as b, budget_read as br
from collections import Counter
from contextlib import redirect_stdout,redirect_stderr
from types import SimpleNamespace as NS
from unittest.mock import patch
import io,socket,sys

def run(out,official):
    cert=read(use(official,'verified.json'))
    assert cert['plan']==b.PLAN_HASH and cert['upstream']==b.deck.UPSTREAM
    records=rows(use(official,'samples.jsonl'))
    expected=read(use(official,'summary.json'))
    assert len(records)==cert['observations']==168
    blocked=Counter();calls=Counter();kept=[]
    summaries={}
    with patch.object(socket.socket,'connect',side_effect=RuntimeError('offline replay only')) as net:
        sc,links,tasks=b.materialize()
        _,c,fee=br.audit(sc,tasks,cert['stages'])
        assert fee==cert['usage']
        assert all(all(obs[k]==v for k,v in w.items()) for obs,w in zip(records,links,strict=True))
        def accept(**opts):
            messages=opts['messages']
            if not messages[0]['content'].startswith('You are a strict educational content evaluator.'):
                blocked['other']+=1
                raise RuntimeError('Non-Content unavailable. Do not use any other field.')
            key=b.deck.digest(messages)
            assert opts['model']==b.deck.MODEL and opts['temperature']==0 and opts['max_completion_tokens']==2500
            j=c[key];calls[key]+=1
            if j.get('status')!=200:
                blocked['transport']+=1
                raise RuntimeError('Original Content transport unavailable, failure retained')
            assert j['model']==b.deck.MODEL
            return NS(choices=[NS(message=NS(content=j['raw']))])
        dummy=NS(chat=NS(completions=NS(create=accept)))
        with patch.object(sys.modules['openai_helper'],'_get_openai_client',lambda *a,**kw:dummy):
            for key in b.MODELS:
                name=key.split('_')[0]
                inp=rows(use('official02',key+'.jsonl'))
                info=[t for t in records if t['model']==key]
                assert len(inp)==140 and len(info)==28
                selection=[inp[x['index']] for x in info]
                assert all(t['_key']==v['id'] and t['content']==v['body'] for t,v in zip(selection,info,strict=True))
                pred=out/(name+'.pred.jsonl');res=out/(name+'.content_only.jsonl')
                lines(pred,selection);assert not res.exists()
                opt=['--model',b.deck.MODEL,'--workers','1','--max_retries','1','--max_tokens','2500',
                       '--pred',str(pred),'--gold',str(b.deck.ARCH/'gold.jsonl'),'--out',str(res)]
                buf=io.StringIO()
                with redirect_stdout(buf),redirect_stderr(buf):
                    assert sc.main(opt)==0
                msg=buf.getvalue()
                (out/(name+'.log')).write_text(msg,'utf8')
                summary=json.JSONDecoder().raw_decode(msg[msg.rindex('{\n  "pred"'):])[0]
                tally=summary['content']
                assert summary['new']==summary['samples']==28 and summary['missing_gold']==0
                ref=expected['totals'][name]['all']
                assert tally['scored']==ref['scored'] and tally['avg_scores']==ref['official_one_decimal']
                by={w['_key']:w for w in rows(res)}
                assert len(by)==28
                for x in info:
                    row=by[x['id']]
                    assert row['content_scores']==x['scores']
                    if x['scores'] is not None:assert row['content_reason']==x['reason']
                    kept.append(dict(name=name,idx=x['index'],q=x['q'],request=x['request'],scores=row['content_scores']))
                summaries[name]=dict(n=28,scored=tally['scored'],scores=tally['avg_scores'])
        assert net.call_count==0 and calls==Counter(y['request'] for y in records)
    lines(out/'samples.jsonl',kept)
    write(out/'verified.json',dict(stage=official,upstream=cert['upstream'],grader=b.deck.GRADER,
         endpoint=cert['endpoint'],model=cert['model'],api=0,updates=0,offline=True,blocked=blocked,summary=summaries,
         cached_requests=len(calls),replayed=sum(calls.values()),scope='Only Content scores are admissible from this replay.'))
    (out/'仅核对正文.md').write_text('仅核验 Content 的逐项分数、原因、失败与均值。除正文外的所有语义服务请求均已拦截，原版输出中任何其他任务的结果均不予使用。','utf8')
    print(summaries,blocked)
