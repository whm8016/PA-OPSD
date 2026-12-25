"""Resume only unscored IC requests with a longer transport read deadline."""
from pathlib import Path
import sys
from . import ic,ic_resume
from ..dk_teacher128 import teacher


def main(out):
    ledger=out.parent
    prior={f:ic.read(f) for f in ledger.glob('call*/*.error')}
    assert any(x['kind']=='APITimeoutError' for x in prior.values())
    for f,x in prior.items():
        if x['kind']=='AssertionError':
            # Verify a length-limited attempt before retrying the same original
            # message. Keep the rejected body out of the valid score set.
            r=ic.read(f.with_suffix('.json'))
            assert r['model']==ic.ic.MODEL and r['choices'][0]['finish_reason']=='length'
            assert r['usage']['completion_tokens']==ic.read(ledger/'prep01/config.json')['max_tokens']
        else:
            assert x['kind'] in {'APITimeoutError','RateLimitError','APIConnectionError'}
    base=teacher.service
    def patient():
        client,config=base()
        resource=client.chat.completions
        invoke=resource.create
        def request(**kw):
            assert kw['timeout']==120 and client.max_retries==0
            # Per-request HTTP deadline only. Do not change any model request fields.
            kw['timeout']=360
            return invoke(**kw)
        resource.create=request
        return client,config
    ic.dump(out/'transport.json',dict(timeout=360,previous=120,sdk_retries=0,
                  entry=ic.sha(Path(__file__)),service=ic.sha(Path(teacher.__file__))))
    try:
        teacher.service=patient
        ic_resume.main(out,2,6.)
    finally:
        teacher.service=base


if __name__=='__main__':
    main(Path(sys.argv[1]))
