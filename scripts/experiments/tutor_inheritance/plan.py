from .panel import *
import shutil
MODES=['ce','first','delta','shift']
def run(o,phase):
    assert phase in ['probe','short'] and o.name.startswith(phase)
    b=o.parent
    f=b/'pairs01'
    cfg=read(f/'config.json')
    assert cfg['entry']==digest(Path(__file__).with_name('pairs.py')) and cfg['plan']==digest(b/'短批约定.md')
    if phase=='short':
        gate=read(b/'audit_probe02/passed.json')
        assert gate['passed'] and gate['stage']=='probe02' and gate['parent']==cfg['start']
        assert gate['code']==digest(Path(__file__).with_name('worker.py')) and gate['loss']==digest(Path(__file__).with_name('loss.py'))
    o.mkdir()
    for name in ['pairs.jsonl','train.jsonl']:
        assert digest(f/name)==cfg['files'][name]
        shutil.copyfile(f/name,o/name)
    files={g.name:digest(g) for g in o.iterdir()}
    code=Path(__file__).parent
    write(o/'manifest.json',dict(stage=o.name.removesuffix('_in'),mode=phase,lr=0 if phase=='probe' else 1e-5,
        parent=cfg['start'],config=cfg['config'],previous=cfg['previous'],files=files,plan=cfg['plan'],
        code={k:digest(code/k) for k in ('worker.py','loss.py')},arms=[] if phase=='probe' else MODES,seed=1216,api=0))
    print(phase,files)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
