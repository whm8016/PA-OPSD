"""Read-only imports and immutable per-stage local CPU archives."""
import os,sys,json,hashlib,shutil,platform,traceback,contextlib,re,time
from pathlib import Path
from datetime import datetime
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import orjson
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DOC=ROOT/'docs/student_state_research'
OLD=ROOT/'outputs/pa_opsd'
SRC=OLD/'step_state_20261218_r1'
BASE=OLD/'error_followup_20261218_r1'
RUN=OLD/'student_state_research/20261218_r1'
SEED=1218
MONTHS=tuple(f'2021-{m:02d}' for m in range(1,6))
SPLITS=('train','stage','dev')
CONTENT=frozenset(('课内题型','课内知识点','知识点','题型','拓展思维'))
def split(u):
    return 'train' if u<=420 else 'stage' if u<=560 else 'dev'
def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with Path(p).open('rb') as f:
        for line in f:yield orjson.loads(line)
def read(p):return orjson.loads(Path(p).read_bytes())
def default(v):
    if isinstance(v,Path):return str(v)
    if isinstance(v,(tuple,set,frozenset)):return list(v)
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v))
def dumps(x):
    return orjson.dumps(x,default=default,option=orjson.OPT_SERIALIZE_NUMPY|orjson.OPT_APPEND_NEWLINE)
def lines(p,xs):
    with Path(p).open('wb') as f:
        for x in xs:f.write(dumps(x))
def save(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,default=default,allow_nan=False,indent=2)+'\n',encoding='utf8')
def source(name):
    assert name and name.isidentifier()
    path=RUN/name
    assert read(path/'status.json')['status']=='done',name
    return path
def sign(out,ps,name='inputs.json'):
    files={str(p.relative_to(ROOT)):sha(p) for p in ps}
    save(out/name,files)
    return files
def checkfile(path,value):
    assert sha(path)==value,(path,value)
def disk():
    return shutil.disk_usage(ROOT).free
def execute(stage,name,args):
    import importlib
    assert __debug__ and stage.isidentifier() and name.isidentifier()
    assert disk()>128*2**20,'Low disk space'
    out=RUN/name;out.mkdir(parents=True,exist_ok=False)
    start=time.time()
    spec=dict(stage=stage,name=name,args=args,started=now(),api=0,gpu=False,sealed=False,
              seed=SEED,free=disk(),python=sys.version,system=platform.system(),numpy=np.__version__)
    save(out/'status.json',dict(status='running',started=now(),pid=os.getpid()))
    try:
        code=out/'code';code.mkdir()
        for p in sorted(HERE.glob('*')):
            if p.suffix in ('.py','.tsv','.json','.txt','.md'):shutil.copyfile(p,code/p.name)
        spec['code']={p.name:sha(p) for p in code.iterdir()}
        spec['design']={p.name:sha(p) for p in DOC.glob('*.md')}
        save(out/'config.json',spec)
        with (out/'run.log').open('w',encoding='utf8',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            print(now(),stage,name,args,flush=True)
            importlib.import_module(stage).run(out,*args)
            print(now(),'done',flush=True)
        for p in out.iterdir():
            if p.is_file() and p.suffix in ('.npz','.jsonl','.npy','.parquet','.json') and p.name!='status.json':
                assert p.stat().st_size,(name,p.name)
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.iterdir() if p.is_file() and p.name!='status.json'}
        save(out/'status.json',dict(status='done',elapsed=time.time()-start,ended=now(),free=disk(),files=files))
        print(name,(out/'run.log').read_text('utf8')[-900:])
    except BaseException:
        (out/'failure.log').write_text(traceback.format_exc(),encoding='utf8')
        save(out/'status.json',dict(status='failed',elapsed=time.time()-start,ended=now(),free=disk()))
        raise
