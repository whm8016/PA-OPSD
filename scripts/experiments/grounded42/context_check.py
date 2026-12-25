"""Compare what the deployed tutor and the official Content judge can actually verify."""
import sys
import re
from collections import Counter,defaultdict
from unittest.mock import patch
from . import R,SRC,read,rows,sha,dump,lines,card,header,qid
from .references import cited,extract
from .judge import deck,D
from ..dk_joint42.history import archive
from ..dk_teacher128.evidence import date,result,raw

def visible_record(x,ev,answer):
    visible={h.splitlines()[0].strip("[]") for h in card(x)['可引用历史']}
    earlier=defaultdict(set)
    history=[]
    ids=set(cited(answer))-{qid(x)}
    for text in ev['prior']:
        k=text.splitlines()[0].strip("[]")
        assert date(text)<date(header(x))
        earlier[k].add(result(text))
        if k in ids:history.append(dict(q=k,t=date(text),outcome=result(text),on=text in ev['visible']))
    assert visible<=earlier.keys()
    parts=extract(answer,qid(x),earlier,ev['ties'],visible,set())
    def isset(key):return bool(parts.get(key))
    return dict(used=parts,earlier=history,metrics=dict(explicit=bool(ids),oncard=isset('on'),
        outside=isset('outside'),offcard_prior=bool(set(parts['outside'])&set(earlier)),
        tied=isset('same_time'),unknown=isset('missing'),all_out=bool(ids) and not isset('on'),
        all_in=bool(ids) and not isset('outside'),wrong_only=isset('wrong_only')))

def message(sc,gold,pred):
    calls=[]
    class Intercepted(Exception):pass
    def stub(**kw):
        calls.append(kw['messages'])
        raise Intercepted
    with patch.object(sc,'chat_completion_with_retry',stub):
        try:sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),pred,gold)
        except Intercepted:pass
    assert len(calls)==1
    msg=calls[0]
    assert [x['role'] for x in msg]==['system','user'] and msg[1]['content']=='GOLD:\n'+gold+'\n\nMODEL:\n'+pred+'\n'
    return msg

def run(folder):
    p=R/folder;dest=p/'context'
    ref=p/'stats.json'; meta=read(ref)
    assert sha(p/'answers.jsonl')==meta['answers']
    answers=rows(p/'answers.jsonl');evs=archive(True)
    sc,gold=deck.source()
    gold={x['_key']:sc._norm_text(x['content']) for x in gold}
    initial=rows(D/'baseline.jsonl')
    assert sha(D/'baseline.jsonl')==read(D/'replay.json')['sha']
    basekeys={(x['id'],x['k']):x['key'] for x in initial}
    new={k:rows(D/(k+'.jsonl')) for k in meta['scored'] if k not in ('start','a','b')}
    by=defaultdict(list);pre=None;n=0
    for j,((x,e),a) in enumerate(zip(evs,answers,strict=True)):
        current=qid(x);key=x['id'];g=gold[key]
        assert a['q']==current and a['id']==key and len(e['prior'])<=199
        v=visible_record(x,e,g)
        by['expert'].append(dict(i=j+1,q=current,now=date(header(x)),**v))
        for k in meta['groups']:
            reply=a[k];s=sc._norm_text(reply['content'])
            z=visible_record(x,e,s)
            flags=z['metrics']
            flags['same_as_expert']=bool((set(z['used']['brackets'])&set(v['used']['brackets']))-{current})
            grade=reply['scores'];hm=grade['history_score'] if grade else None
            mark=reply['mark']['code'] if reply['mark'] else None
            proof=None
            if k in meta['scored'] and s:
                m=message(sc,g,s);n+=1
                if pre is None:pre=m[0]['content']
                assert pre==m[0]['content']
                proof=deck.digest(m)
                saved=basekeys[key,k] if k not in new else new[k][j]['key']
                assert proof==saved
            by[k].append(dict(i=j+1,q=current,now=date(header(x)),message=proof,history_score=hm,mark=mark,
                  expert_outside=v['metrics']['outside'],**z))
    assert pre and len(evs)==len(gold)==140
    dest.mkdir()
    out={}
    for k,ls in by.items():
        file=dest/(k+'.jsonl')
        lines(file,ls)
        report=dict(n=len(ls),sha=sha(file),people={f:sum(x['metrics'][f] for x in ls) for f in ls[0]['metrics']})
        if k!='expert':
            report['high_history']={}
            for category,fn in [('all',lambda x:True),('expert_outside',lambda x:x['expert_outside']),
                    ('unverified',lambda x:bool(set(x['mark'] or '')&set('HOK'))),
                    ('supported',lambda x:'L' in (x['mark'] or '') and not bool(set(x['mark'] or '')&set('HOK'))),
                    ('past_action',lambda x:'H' in (x['mark'] or '')),
                    ('wrong_recall',lambda x:'O' in (x['mark'] or '')),
                    ('oncard',lambda x:x['metrics']['oncard'])]:
                ok=[x for x in ls if fn(x) and x['history_score'] is not None]
                report['high_history'][category]=dict(n=len(ok),four_or_five=sum(x['history_score']>=4 for x in ok),
                    mean=sum(x['history_score'] for x in ok)/len(ok) if ok else None,
                    indices=[x['i'] for x in ok if x['history_score']>=4])
        out[k]=report
        print(k,report['people'],{a:(c['four_or_five'],c['n']) for a,c in report.get('high_history',{}).items()})
    dump(dest/'proof.json',dict(source=sha(ref),api=0,matched=n,system=pre,upstream=deck.UPSTREAM,reference=deck.REFERENCE,
        grader=deck.GRADER,records=sha(raw/'dev_prompts.jsonl'),code=sha(SRC/'context_check.py'),results=out))
if __name__=='__main__':run(sys.argv[1])
