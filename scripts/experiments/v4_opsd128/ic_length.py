"""One length-sensitivity check on the sole empty, length-terminated IC request."""
from pathlib import Path
import sys
from . import ic, ic_resume
from ..dk_teacher128 import teacher


def run(out):
    ledger=out.parent
    before=ic.read(ledger/'bounded01/verified.json')
    assert before['usage']['valid']==145
    details=ledger/'bounded01/details.jsonl'
    assert ic.sha(details)==before['hash']
    x,=[v for v in ic.rows(details) if v['status']=='missing']
    assert (x['arm'],x['i'])==('E',99)
    key=x['uid']
    jobs=ic.rows(ledger/'prep01/jobs.jsonl')
    done={p.stem for p in ledger.glob('call*/*.ok')}
    assert [j['uid'] for j in jobs if j['uid'] not in done]==[key]
    assert not any((p.parent/'length_check.json').exists() for p in ledger.glob('call*/*.claim'))
    failures=[]
    for request in ledger.glob('call*/'+key+'.claim'):
        raw=request.with_suffix('.json')
        if raw.exists():
            r=ic.read(raw)
            assert r['model']==ic.ic.MODEL and r['choices'][0]['finish_reason']=='length'
            assert not r['choices'][0]['message']['content'] and r['usage']['completion_tokens']==12288
            failures.append(ic.sha(raw))
    assert len(failures)==2
    ic.dump(out/'length_check.json',dict(arm='E',i=99,uid=key,previous=12288,max_tokens=24576,
        timeout=900,sdk_retries=0,max_calls=1,prior=failures,baseline=before['hash'],entry=ic.sha(Path(__file__))))
    original=teacher.service
    sent=0
    def service():
        client,gateway=original()
        resource=client.chat.completions
        create=resource.create
        def once(**kw):
            nonlocal sent
            assert sent==0 and client.max_retries==0 and kw['max_tokens']==12288
            assert ic.digest(kw['messages'])==key
            sent+=1
            return create(**dict(kw,max_tokens=24576,timeout=900))
        resource.create=once
        return client,gateway
    try:
        teacher.service=service
        ic_resume.main(out,1,6.)
    finally:
        teacher.service=original
    assert sent==1 and ic.read(out/'status.json')['calls']==1


if __name__=='__main__':
    run(Path(sys.argv[1]))
