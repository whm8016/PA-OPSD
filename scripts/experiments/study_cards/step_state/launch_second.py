"""Generational update on exact frozen parent snapshots, with no human feedback or new gold labels."""
from .transport import access,launch
from .launch_train import sources
from .tree_launch import origin
from .evolve import PLANS
from .io import sha,use,read,rows,write,lines
from . import ROOT,DIR

def run(out,mode,panel,parent,checked=None):
    cfg=read(use(panel,'checks.json'))
    if 'extra' in cfg:
        assert cfg['extra']==sha(ROOT/'局部纠错补充约定.md')
        assert sha(use(cfg['panel'],'samples.jsonl'))==sha(use(panel,'samples.jsonl'))
        assert list(cfg['arms'])==['slotblank','slotnote','hard']
        assert read(use(cfg['audit'],'verified.json'))['check']==cfg['screen']
    rep=read(use(parent,'verified.json'))['seed']
    assert cfg['plans']==[sha(ROOT/k) for k in PLANS] and cfg['prompt']==sha(DIR/'coach.py')
    ancestor=origin([parent],['live'])['live_'+str(rep)]
    train=rows(use(panel,f'seed{rep}.jsonl'));disc=rows(use(panel,'discover.jsonl'))
    files=sources()
    src={k:sha(v) for k,v in files.items()}
    if mode=='evolve_smoke':
        train=train[:cfg['batch']];disc=disc[:8]
    else:
        assert mode=='evolve'
        valid=read(use(checked,'verified.json'))
        assert valid['training_files']==src and valid['passed'] and valid['mode']=='evolve_smoke'
        assert valid['panel']==sha(use(panel,'samples.jsonl'))
        assert list(valid['arms'])==list(cfg['arms'])
    lines(out/'discovery.jsonl',disc)
    spec=dict(mode=mode,n=len(train),discover=len(disc),rep=rep,training_files=src,
          **{k:cfg[k] for k in ('rank','batch','lr','arms','plans','guide','key','note')},
          parent=read(use(parent,'verified.json'))['source'],origin_sha=ancestor['sha'],
          ancestor_file='../'+ancestor['remote']+'/result/live/adapter_model.safetensors',ancestor=ancestor['state'])
    if 'extra' in cfg:
        assert 'slotnote' in files['train_policy.py'].read_text(encoding='utf8')
        spec['extra']=cfg['extra']
    launch(out,panel,train,spec,dict(files,**{'discover.jsonl':out/'discovery.jsonl'}),
        f'{access.PY} -u v3.py step-state {access.MODEL}',1500 if mode=='evolve_smoke' else 5000)
