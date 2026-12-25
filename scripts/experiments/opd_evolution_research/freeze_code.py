"""Stage precisely the legacy functions that are used, with provenance and an import check."""
import ast,shutil,subprocess as sp,sys,os
from .common import *
def gather():
    lib="""import math,sys,shutil,torch
from contextlib import nullcontext
from gpu_shared import parameters,digest
from safetensors.torch import load_file,save_file
lib=sys.modules[__name__]
"""
    sources={}
    d=DIR.parent/'study_cards'
    for file,names in [('bridge_opd.py',['sample']),('plan_a/warm.py',['change']),('math_teacher/mechanism_worker.py',['delta','save_model'])]:
        path=d/file
        t=path.read_text('utf8');refs={z.name:z for z in ast.parse(t).body if isinstance(z,ast.FunctionDef)}
        sources[file]=dict(file=sha(path))
        for name in names:
            z=refs[name]
            start=min([z.lineno]+[r.lineno for r in z.decorator_list])
            fn='\n'.join(t.splitlines()[start-1:z.end_lineno])
            lib+='\n'+fn+'\n'
            sources[file][name]=hashstr(fn)
    return lib,sources
def run(out,tests,stage):
    assert read(use(tests,'summary.json'))['passed']>=6
    src=rows(use(stage,'tasks.jsonl'))
    lines(out/'samples.jsonl',[dict(idx=v['idx'],q=v['q'],u=v['u']) for v in src])
    folder=out/'flat';folder.mkdir()
    lib,parts=gather()
    (folder/'lib.py').write_text(lib,'utf8',newline='\n')
    fixed=DIR.parent/'action_distillation'
    for name,path in {'cycles.py':fixed/'cycles.py','v3.py':fixed/'v3.py','train.py':fixed/'train.py',
        'gpu_shared.py':DIR.parent/'study_cards/math_teacher/gpu_shared.py','gpu.py':BASE/'math_state_20261218_r1/autodl01/gpu.py',
        'tutor_steps.py':out/'code/tutor_steps.py','free_gpu.py':out/'code/free_gpu.py'}.items():
        shutil.copyfile(path,folder/name)
        assert sha(path)==sha(folder/name)
    assert 'tutor-steps' in (folder/'cycles.py').read_text('utf8')
    assert 'action_kl' in (folder/'v3.py').read_text('utf8')
    for f in folder.glob('*.py'):compile(f.read_text('utf8'),f.name,'exec')
    check="""import sys,torch,lib,train,v3,tutor_steps,gpu_shared,gpu,free_gpu,runpy,inspect,os
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
assert v3.core is train
assert callable(lib.sample) and callable(lib.delta) and callable(lib.save_model)
sys.argv=['cycles.py','tutor-steps','fake','freeze']
try:runpy.run_path('cycles.py',run_name='__main__')
except RuntimeError as exc:assert 'verified offline cycles.py' in str(exc),str(exc)
else:raise AssertionError('unsigned payload entered GPU code')
print('Uniform import and cycles dispatch verified',torch.__version__)
"""
    flags=dict(cwd=folder,capture_output=True,text=True,encoding='utf8',creationflags=getattr(sp,'CREATE_NO_WINDOW',0))
    r=sp.run([sys.executable,'-B','-X','utf8','-c',check],**flags)
    print(r.stdout,r.stderr);r.check_returncode()
    h=sp.run([sys.executable,'-B','-X','utf8','cycles.py','--help'],**flags)
    print(h.stdout[:300]);h.check_returncode()
    assert 'freeze' in h.stdout and 'execute' in h.stdout
    sig={x.name:sha(x) for x in folder.glob('*.py')}
    assert len(sig)==8
    write(out/'sources.json',parts)
    write(out/'ready.json',dict(ok=True,checks=tests,stage=stage,files=sig,examples=sha(use(stage,'tasks.jsonl')),steps=0,api=0))
    print(sig)
