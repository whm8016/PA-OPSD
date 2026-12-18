from .pack import *
from ..math_weight.pack import verify
from ..lesson_rank.pack import FOLDERS

def run(out):
    out.mkdir()
    old=BASE/'fit01/result'
    receipt=load(BASE/'audit_fit01/verified.json')
    assert receipt['ok'] and receipt['stage']=='fit01' and receipt['done']==sha(old/'done.json')
    assert verify(old)['inputs']==receipt['panel']==sha(BASE/'panel01/manifest.json')
    assert receipt['code']==sha(Path(__file__).with_name('learn.py'))
    raw=FOLDERS[0]/'generate/responses.jsonl'
    assert sha(raw)==load(BASE/'probe_panel01/manifest.json')['models']['uniform']['raw']
    dev=read(BASE/'panel01/dev.jsonl')
    assert sha(BASE/'panel01/dev.jsonl')==load(BASE/'panel01/manifest.json')['files']['dev.jsonl']
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    assert len(dev)==len({r['id'] for r in dev})==140
    for x,r in zip(dev,read(raw),strict=True):
        assert x['id']==r['id'] and x['prompt']==prompt(tok,x['public'])==r['prompt']
        assert x['prediction']==r['prediction'] and set(x)=={'public','prompt','prediction','j','id','q'}
        facts(x)
    info={}
    for a in ['fixed','mixed']:
        w=old/a/'adapter_model.safetensors';cfg=old/a/'adapter_config.json'
        assert sha(w)==receipt['result'][a]['weight']
        assert load(cfg)['r']==load(FOLDERS[0]/'adapter/adapter_config.json')['r']
        info[a]=dict(sha=sha(w),cfg=sha(cfg),short=sha(old/(a+'_dev.jsonl')))
    write(out/'dev.jsonl',dev)
    save(out/'manifest.json',dict(models=info,raw=sha(raw),seed=1216,lr=0,plan=sha(BASE/'全文预案.md'),
        files={'dev.jsonl':sha(out/'dev.jsonl')},entry=sha(Path(__file__))))
    print(len(dev),info)
if __name__=='__main__':run(BASE/sys.argv[1])
