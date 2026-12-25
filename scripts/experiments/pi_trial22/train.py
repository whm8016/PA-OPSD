"""Fresh independent continuations and verified, isolated smoke runs."""
from .run import *
import zipfile,time,importlib.util,os
T=B/'teachcheck_20261221_r1/c_full01/payload'
F=O/'probe02'
def package(job,arm,short):
    d=job/'payload';d.mkdir(parents=True)
    ref=read(T/'bind.json')
    for k,v in ref['sha'].items():assert sha(T/k)==v
    manifest=read(F/'manifest.json')
    assert manifest['parent']==PIN and manifest['cfg']==CFG
    assert sha(F/'fit.jsonl')==manifest['fit'] and sha(F/'dev.jsonl')==manifest['dev_sha']
    assert sha(A/'adapter_model.safetensors')==PIN
    for k in ['gpu.py','corelearn.py','deterministic.py','prior.py']:shutil.copyfile(T/k,d/k)
    with zipfile.ZipFile(T/'code.zip') as src,zipfile.ZipFile(d/'code.zip','x') as z:
        for name in src.namelist():
            b=src.read(name)
            if name.endswith('/plan_a/warm.py'):
                b=b.replace(ref['parent'].encode(),PIN.encode()).replace(b'3a2ecd27bc4f58d4a9e71a4aaaae5e3542f91310bac7f773ac99136c5e9764f6',CFG.encode())
                assert PIN.encode() in b and CFG.encode() in b
            z.writestr(src.getinfo(name),b)
    code=(T/'learn.py').read_text('utf8')
    for old,new in [(ref['parent'],PIN),(ref['sha']['code.zip'],sha(d/'code.zip')),
        (ref['sha']['fit.jsonl'],manifest['fit']),('reliable128_20261221_r1/final01/fit.jsonl',F.as_posix().split('pa_opsd/')[1]+'/fit.jsonl'),
        ('main24_20261221_r1/equal_fit02/payload/dev.jsonl',F.as_posix().split('pa_opsd/')[1]+'/dev.jsonl')]:
        assert code.count(old)==1,old
        code=code.replace(old,new)
    (d/'learn.py').write_text(code,'utf8',newline='\n')
    compile(code,'learn.py','exec')
    for name in ['fit','dev']:
        data=rows(F/(name+'.jsonl'))
        save(d/(name+'.jsonl'),data[:4] if short else data)
    cfg=dict(arm=arm,short=short,parent=PIN,plan=sha(F/'manifest.json'),uuid=gpu.device(PORT),
            budget=dict(limit=192,batch=1),sha={k:sha(d/k) for k in ref['sha']})
    dump(d/'bind.json',cfg)
    return d
def verify(d):
    src=d/'payload/learn.py'
    spec=importlib.util.spec_from_file_location('paired_check',src)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    check=m.verify(d)
    assert check['parent']==PIN and check['budget']==dict(limit=192,batch=1)
    assert all(v['content'].strip() for v in rows(d/'result/responses.jsonl'))
    check['sha']=sha(d/'result/responses.jsonl')
    dump(d/'verified.json',check)
    return check
def one(root,arm,short):
    name=root.name+'_'+arm+('_short' if short else '_fit')
    job=O/name
    stage=root/name
    d=package(stage,arm,short)
    pre=O/(root.name+'_'+arm+'_short')
    if not short:
        assert read(pre/'verified.json')['steps']==1
        assert rows(pre/'payload/fit.jsonl')==rows(d/'fit.jsonl')[:4]
    cmd=f'env OPSD_EXPECTED_CARD={gpu.device(PORT)} PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 {gpu.PY} -B -u gpu.py {gpu.BASE} {REMOTE}'
    print('starting',name,flush=True)
    res=gpu.launch(PORT,name,{k.name:k for k in d.iterdir()},cmd)
    shutil.copytree(d,job/'payload')
    c=verify(job)
    if not short:
        assert c['step1']==read(pre/'verified.json')['step1']
        assert rows(job/'result/rollouts.jsonl')[:4]==rows(pre/'result/rollouts.jsonl')
    print('verified',name,c['steps'],c['final'],flush=True)
    return c
def run(root,arms,mode):
    assert mode in ('smoke','fit','both') and arms in ['CB','CBA','BC','BCA','A','B','C']
    dump(root/'config.json',dict(arms=arms,mode=mode,code=sha(Path(__file__)),source=sha(F/'manifest.json'),port=PORT,console=False,flags=subprocess.CREATE_NO_WINDOW))
    while not (F/'status.json').exists():time.sleep(8)
    assert read(F/'status.json')['ok'] and read(O/'probe02_p128/verified.json')['n']==128
    for short in [True,False]:
        if short and mode=='fit' or not short and mode=='smoke':continue
        for arm in arms:
            one(root,arm,short)
        if {'C','B'}<=set(arms):
            tag='_short' if short else '_fit'
            def trace(a):return rows(O/(root.name+'_'+a+tag)/'result/rollouts.jsonl')
            l,r=trace('B'),trace('C')
            assert all((v['id'],v['prompt'],v['gold'])==(w['id'],w['prompt'],w['gold']) for v,w in zip(l,r,strict=True))
            assert all(v['tokens']==w['tokens'] and v['ce']==w['ce'] for v,w in zip(l[:4],r[:4]))
            dump(root/('paired'+tag+'.json'),dict(prompt_and_gold=True,first_rollout=True,kl={k:[v['kl'] for v in trace(k)[:4]] for k in 'BC'}))
if __name__=='__main__':
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    root=O/sys.argv[1]
    try:run(root,*sys.argv[2:])
    except BaseException:dump(root/'status.json',dict(ok=False));raise
    dump(root/'status.json',dict(ok=True))
    if sys.argv[3]!='smoke':
        from ..history_retrieval420.live_train import idle
        idle(PORT,root)
