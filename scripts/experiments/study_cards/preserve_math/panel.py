"""Freeze disjoint prompts and exact raw token targets before starting either branch."""
from ..batch_cross.panel import BASE as SOURCE,checked,ORIG,INIT,Tokenizer,prompt
from ...tutor_repair.task import facts,split,q,H,read,rows,write,add,digest
from pathlib import Path
import sys,shutil

BASE=SOURCE.parent/'preserve_math_20261217_r1'
HERE=Path(__file__).parent

def run(out):
    out.mkdir()
    s=SOURCE/'spans01'
    check=checked(SOURCE/'cpu01')
    m=checked(s)
    assert check['source']==digest(s/'done.json')=='07593b8b67902d6667032555f71204cb547c27e3115c4a989c30a4d625810d59'
    assert checked(SOURCE/'fit01/result')['weights'][0]==INIT
    assert digest(ORIG/'adapter/adapter_model.safetensors')==INIT
    assert digest(SOURCE/'panel01/dev.jsonl')=='7e3685cf1a0ad8e0ca123d4fa129cd8e3da205651ed08ddfbb0099775be560ef'
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    dev=rows(SOURCE/'panel01/dev.jsonl')
    shutil.copyfile(SOURCE/'panel01/dev.jsonl',out/'dev.jsonl')
    train=[]
    for task in ('repair','keep'):
        entries=rows(s/(task+'.jsonl'))
        assert len(entries)==16 and sum(len(x['tokens']) for x in entries)==m['sizes'][task]
        for x in entries:
            assert x['task']==task and ('bad' in x)==(task=='repair')
            if task=='repair': assert x['bad']!=x['tokens'][0]
            v={k:x[k] for k in ['id','q','public','prediction','prompt','task','tokens','context','bad'] if k in x}
            add(out/(task+'.jsonl'),v)
            train.append(v)
    assert len(dev)==140 and len({x['id'].split('||')[0] for x in train+dev})==172
    assert len({x['q'] for x in train})==32 and not {x['q'] for x in train}&{x['q'] for x in dev}
    for x in train+dev:
        assert facts(x)[0]==x['q'] and prompt(tok,x['public'])==x['prompt']
    seen={q(t) for x in train for t in split(x)[1][H]}
    assert [i for i,x in enumerate(dev,1) if x['q'] in seen]==[15,54,57,62,122]
    loss={'objective.py':check['loss'],'pivot_loss.py':check['base']}
    assert digest(HERE.parent/'batch_cross/objective.py')==loss['objective.py']
    assert digest(HERE.parent/'pivot_math/learn.py')==loss['pivot_loss.py']
    write(out/'manifest.json',dict(lr=1e-5,seed=1216,arms=['repair','preserve'],init=INIT,
        code=digest(__file__),plan=digest(BASE/'预案.md'),spans=digest(s/'done.json'),loss=loss,
        files={f.name:digest(f) for f in out.glob('*.jsonl')}))
    print('ready',len(train),len(dev),m['sizes'])
if __name__=='__main__':run(BASE/sys.argv[1])
