"""Grade verified first answers, with one cap for all five arms including retries."""
from ..sft_foundation23.common import *
from ..sft_foundation23 import grade
from ..sft_foundation23.analysis import get_paths
from ..sft_foundation23.grade_fourth import probe
from ..dk_teacher128.grade import execute
from ..opd_evolution_research.endpoint import measure
import sys,time,os,ctypes,subprocess
CAP=735
RETRIES=35
ARMS="AEBCD"
def verify_source(root,arm,job):
    d=root/job
    signed=read(d/'verified.json')
    gpu_job=root/(job+'_gpu')
    f=gpu_job/'result/responses.jsonl'
    assert arm in ARMS and len(arm)==1 and signed==read(gpu_job/'verified.json')
    assert signed['sha']==sha(f) and signed['parent']==V4_SHA and signed['arm']==arm and not signed['short']
    assert (signed['fit'],signed['dev'],signed['steps'])==(128,140,32)
    assert signed['budget']==dict(limit=384,batch=1) and signed['teacher_unchanged'] and signed['reloaded']
    assert signed['grad_min']>0 and signed['step1']!=signed['init'] and signed['step1']!=signed['final']
    assert (d/'exit.txt').read_text().strip()=='0'
    assert signed['adapter']==sha(gpu_job/'result/adapter/adapter_model.safetensors')
    dev=rows(V/'pack01/v4/dev.jsonl')
    assert rows(gpu_job/'payload/dev.jsonl')==dev
    base=rows(get_paths('v4_public')[1])
    samples=rows(f)
    assert len(dev)==len(samples)==140 and len({x["id"] for x in dev})==140
    for x,y,b in zip(dev,samples,base,strict=True):
        assert x['id']==y['id']==b['id'] and y['prediction']==x['prediction']==b['prediction']
        assert y['prompt']==prompt(x['public'])==b['prompt'] and not y['raw']
        assert y['content']==engine().decode(y['tokens'],skip_special_tokens=True)
        assert y['stop']==(y['tokens'][-1] in EOS) and (y['stop'] or len(y['tokens'])==384)
        assert 0<len(y['tokens'])<=384 and not EOS.intersection(y['tokens'][:-1])
    assert signed['truncated']==sum(not x['stop'] for x in samples) and signed['empty']==sum(not x['content'].strip() for x in samples)
    refs=gold()
    assert signed['diagnosis_fixed_offline']==measure([refs[x['id']]['diagnosis'] for x in dev],[x['prediction'] for x in dev])
    return f

def once(out,arm,job):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    root=out.parent
    assert os.environ.get('OPSD_EVAL_PROVIDER','bupt')=='bupt' and os.environ['PYTHONHASHSEED']=='0'
    grade.LEDGER=root/'content01'
    grade.CAP=CAP
    src=verify_source(root,arm,job)
    grade.source=lambda tag:{arm:src}[tag]
    dump(out/'input.json',dict(input=src.as_posix(),sha=sha(src),entry=sha(Path(__file__)),upstream=grade.deck.UPSTREAM,scorer=sha(Path(grade.__file__)),model=grade.deck.MODEL,cap=CAP,retries=RETRIES))
    assert grade.deck.UPSTREAM=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    probe()
    grade.main(out,[arm],executor=lambda directory,cap,_,fn:execute(directory,cap,RETRIES,fn))
    print('complete',read(out/(arm+'.verified.json')),flush=True)

def queue(out,*jobs):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert len(set(x[0] for x in jobs))==len(jobs)
    root=out.parent
    launcher=Path(__file__).parents[1]/'harness_forward140/silent.py'
    dump(out/'config.json',dict(jobs=jobs,entry=sha(Path(__file__)),cap=CAP,retries=RETRIES,api_max_ic=180,model=grade.deck.MODEL,upstream=grade.deck.UPSTREAM))
    pending=list(jobs)
    while pending:
        if (out/'stop').exists():raise InterruptedError('local stop requested')
        for name in list(pending):
            job=root/name
            if not (job/'exit.txt').exists():continue
            if (job/'exit.txt').read_text().strip()!='0':
                print('failed GPU stage, no request for',name,flush=True)
                pending.remove(name)
                continue
            arm=name[0]
            step=root/(out.name+'_'+arm)
            step.mkdir()
            args=[sys.executable,'-B','-X','utf8',str(launcher),str(step),'scripts.experiments.v4_opsd128.score','one',arm,name]
            print('invoke',name,flush=True)
            with (out/(arm+'.log')).open('xb') as log:
                subprocess.run(args,creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=subprocess.STDOUT,check=True,
                               env=dict(os.environ,PYTHONHASHSEED='0'))
            report=read(step/(arm+'.verified.json'))
            print(report,flush=True)
            assert report['total']==140 and report['n']==140
            pending.remove(name)
        if pending:time.sleep(10)
    dump(out/'status.json',dict(calls=grade.budget(root/'content01/calls'),groups=jobs))
if __name__=='__main__':
    (once if sys.argv[2]=='one' else queue)(Path(sys.argv[1]),*sys.argv[3:])
