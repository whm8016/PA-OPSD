"""Build public-only packets first. No demonstration lookup at prediction time."""
import sys,json,shutil
from pathlib import Path
from threadpoolctl import threadpool_limits
from .evidence_card import Harness,validate,protocol,card
from .live_gpu import ROOT,sha,dump,read,rows
from .cardpool import lines

source=ROOT.parent/'official_harness_20261222_r2'
def run(out):
    src=source/'release02'
    folder=out/'bundle'
    shutil.copytree(src/'bundle',folder)
    dump(folder/'binding.json',protocol(folder))
    runner=Harness(folder)
    pin=read(src/'status.json')['generated']
    dump(out/'config.json',dict(public=sha(ROOT/'pool01/public.jsonl'),source=pin,code=sha(Path(__file__)),protocol=runner.id,api=0))
    raw=rows(ROOT/'pool01/public.jsonl')
    for part,panel in [('train',raw[:420]),('dev',raw[420:])]:
        p=src/f'{part}_sft420.jsonl'
        assert sha(p)==pin[p.name]
        result=[]
        for z,x in zip(panel,rows(p),strict=True):
            r=validate(z)
            assert r['sample_id']==x['id']
            y=card(x,r['question_info'],r['history_info'],runner.base.paths,runner.id)
            if part=='dev':assert y==runner.predict(z)
            result.append(y)
        lines(out/f'{part}.jsonl',result)
        print(part,len(result),flush=True)
    first=raw[449]
    assert runner.predict(first)==runner.predict(dict(first,target='forged',messages=first['messages']+[dict(role='assistant',content='[1000]')]))
    try:runner.predict(first,answer=lambda x:'')
    except ValueError as e:assert 'profile mismatch' in str(e)
    else:raise AssertionError
    dump(out/'status.json',dict(train=sha(out/'train.jsonl'),dev=sha(out/'dev.jsonl'),forged_label=True,reject_unbound=True))
if __name__=='__main__':
    with threadpool_limits(1):run(Path(sys.argv[1]))
