"""Local release checks. Synthetic content tests only, never grade as real responses."""
from .tutor_harness import Harness
from .live_gpu import ROOT,rows,read,dump,sha
from .live import cc,fields
from .cardpool import lines
from pathlib import Path
import json,sys,copy
def run(o):
    d=o.parent/'recall01'
    h=Harness(d/'bundle')
    raw=rows(ROOT/'pool01/public.jsonl')[420:]
    frozen=rows(d/'dev.jsonl')
    dump(o/'config.json',dict(api=0,profile=h.protocol,entry=sha(Path(__file__)),purpose='synthetic contract checks'))
    checked=[]
    def must_fail(label,func):
        try:func()
        except ValueError as e:checked.append([label,str(e)]);return
        raise AssertionError(label)
    sample=raw[101];cur,hist=cc.unpack(sample)
    a=dict(sample_id=sample['sample_id'],question_info=cur,history_info=hist)
    b=h.predict(a)
    assert b['public']==frozen[101]['public']
    poisoned=dict(a,diagnosis='BAD',reference='INJECT',content='BAD',teacher_notes='INJECT',gold={'history_info':[]})
    assert h.predict(poisoned)==b
    msg=copy.deepcopy(sample);msg['messages'].append(dict(role='assistant',content='INJECT'))
    msg['messages'][0]['content']='INJECT'
    assert h.predict(msg)==b
    altered=copy.deepcopy(a);altered['history_info'][-1]=hist[-1].split('\n时间:')[0]+'\n时间: 2099-02-01T10:00:00\n结果: 错误'
    must_fail('future',lambda:h.predict(altered))
    must_fail('order',lambda:h.predict(dict(a,history_info=hist[::-1])))
    must_fail('private',lambda:h.predict(dict(a,question_info=cur+'\n答案: BAD')))
    must_fail('unbound',lambda:h.predict(a,lambda public:'test'))
    def answer(pub):
        assert pub==b['public']
        return '之前那道[4143]你答对了。'
    answer.protocol=h.protocol
    test=h.predict(a,answer)
    assert test['response']['checks']['requires_review']
    item={k:b[k] for k in ('id','public','protocol')}
    item['content']=test['response']['content']
    assert h.check(a,item)==test['response']
    for k in ['id','public','protocol']:
        must_fail('wrong '+k,lambda:h.check(a,{**item,k:None}))
    empty=h.predict(dict(a,history_info=[]))
    assert not empty['positions']
    repeated=h.predict(dict(a,history_info=[cur]))
    assert not repeated['positions']
    z=h.predict(raw[7])
    assert z['public']==frozen[7]['public']
    tie=cc.unpack(raw[7])[1][-1]
    assert 199 in z['positions'] and fields(tie)['date']==fields(cc.unpack(raw[7])[0])['date']
    lines(o/'example_input.jsonl',[a]);lines(o/'example_response.jsonl',[item])
    dump(o/'summary.json',dict(fail_closed=checked,empty=empty['positions'],current_excluded=repeated['positions'],
        tied=z['positions'],poison_equivalent=True,synthetic=test['response']))
    print(checked,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
