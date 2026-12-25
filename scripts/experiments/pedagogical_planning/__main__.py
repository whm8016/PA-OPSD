"""python -B -X utf8 -m scripts.experiments.pedagogical_planning old|new stage_module name [args]"""
from .common import *
import subprocess as sp,traceback,importlib,ctypes
def launch(scope,mod,name,*args):
    root={'old':F,'new':NEW}[scope]
    assert all(re.fullmatch('[a-z0-9_]+',k) for k in (mod,name))
    assert name.startswith('decision_') if scope=='old' else True
    assert shutil.disk_usage(PROJECT).free>1024**3
    d=root/name;d.mkdir(parents=True,exist_ok=False)
    c=d/'code';c.mkdir()
    for f in list(HERE.glob('*.py'))+list(HERE.glob('*.tsv')):shutil.copyfile(f,c/f.name)
    write(d/'config.json',dict(module=mod,args=args,scope=scope,started=now(),python=sys.version,
        hashes={f.name:sha(f) for f in c.iterdir()},plans={p.name:sha(p) for p in [PLAN,POLICY,CONTROL,AUTH]},api=0))
    write(d/'status.json',dict(status='running',started=now()))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',PYTHONHASHSEED='0',PYTHONUTF8='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
             PYTHONPATH=os.pathsep.join([str(PROJECT/'.codex_tmp/diagnosis_probe_deps'),str(PROJECT)]))
    rc=1
    with (d/'run.log').open('xb') as log:
        try:
            rc=sp.run([sys.executable,'-B','-X','utf8','-u','-m',__package__,'--worker',scope,mod,name,*args],
                  stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,creationflags=getattr(sp,'CREATE_NO_WINDOW',0),env=env).returncode
        except BaseException:log.write(traceback.format_exc().encode())
    if not (d/'samples.jsonl').exists():dump(d/'samples.jsonl',[dict(module=mod,arguments=args,rc=rc)])
    write(d/'end.json',dict(status='failed' if rc else 'done',exit=rc,finished=now(),
          files={f.name:sha(f) for f in d.iterdir() if f.is_file() and f.name!='status.json'}))
    (d/'end.json').replace(d/'status.json')
    print(name,rc,read(d/'run.log')[-900:]);return rc
if __name__=='__main__':
    assert __debug__ and Path.cwd()==PROJECT
    if sys.argv[1]=='--worker':
        assert os.name!='nt' or not ctypes.windll.kernel32.GetConsoleWindow()
        scope,mod,name,*args=sys.argv[2:]
        out={'old':F,'new':NEW}[scope]/name
        assert load(out/'config.json')['hashes'][mod+'.py']==sha(HERE/(mod+'.py'))
        importlib.import_module('.'+mod,__package__).run(out,*args)
    else:sys.exit(launch(*sys.argv[1:]))
