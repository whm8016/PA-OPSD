"""Replay and negative tests. No network or model generation."""
import sys,tempfile,shutil,joblib
from pathlib import Path
from threadpoolctl import threadpool_limits
from .official_live import Harness,apply
from .official_pool import prefix,prepare,cc,fields
from .live_gpu import ROOT,rows,dump,read,sha
from .official_implicit import inspect
def run(out):
    root=out.parent
    rel=root/'release02'
    bundle=rel/'bundle'
    harness=Harness(bundle)
    raw=rows(ROOT/'pool01/public.jsonl')
    dump(out/'config.json',dict(release=sha(bundle/'release.json'),source=sha(Path(__file__)),api=0))
    for stage,profile in [('cli01','compact'),('cli02','sft420')]:
        cli=rows(root/stage/(profile+'.jsonl'))
        assert cli==rows(rel/('dev_'+profile+'.jsonl')) and len(cli)==140
    with tempfile.TemporaryDirectory(dir=out) as t:
        folder=Path(t)/'tamper'
        shutil.copytree(bundle,folder)
        (folder/'policy.json').write_text('{}')
        try:Harness(folder)
        except ValueError:pass
        else:raise AssertionError('Tamper accepted')
    sample=raw[449]
    cur,h=cc.unpack(sample)
    assert len(h)==199 and fields(cur)['date']==fields(h[-1])['date']
    x=harness.predict(sample)
    assert '242' in x['chosen'] and 199 in x['positions']
    masked=dict(sample,messages=sample['messages']+[dict(role='assistant',content='[1111]')],target={'content':'[1111]'})
    assert x==harness.predict(masked)
    assert harness.predict({'question_info':cur,'history_info':h,'sample_id':x['id']})==x
    assert harness.predict(sample,mode='strict')['prefix']<199
    for illegal in [[h[-1],h[0]],[h[-1].replace('2021-05-09','2029-05-09')]]:
        try:prefix(dict(question_info=cur,history_info=illegal))
        except ValueError:pass
        else:raise AssertionError('Invalid prefix accepted')
    empty=harness.predict(dict(question_info=cur,history_info=[]))
    assert not empty['positions']
    for idx,expected in [(5,'1104'),(56,'426'),(112,'231')]:
        s=raw[420+idx]
        text=rows(ROOT/'score01/dev420.jsonl')[idx]['raw']
        checks=harness.predict(s,answer=lambda p:dict(content=text))['checks']
        assert expected in [e['q'] for e in checks['links']]
    blind=rows(root/'fit420/train.jsonl')
    expected=[rows(rel/f'train_{p}.jsonl') for p in ('compact','sft420')]
    fit=root/'fit420'
    models={j:(read(fit/f'rank{j}.json')['weights'],joblib.load(fit/f'diag{j}.joblib')) for j in range(1,6)}
    for i,x in enumerate(raw[:420]):
        r=prepare(x,harness.paths)
        j=blind[i]['fold']
        for k,p in enumerate(('compact','sft420')):
            y=apply(r,*models[j],harness.policy['threshold'],p)
            assert y==expected[k][i],(i,p)
        if i%100==0:print(i,flush=True)
    dump(out/'verified.json',dict(train_both=420,dev_both=140,empty=True,tied=True,no_leakage=True,synthetic_reply_tests=3,api=0))
if __name__=='__main__':
    with threadpool_limits(1):run(Path(sys.argv[1]))
