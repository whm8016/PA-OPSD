"""Run one arm on one pinned GPU. Training always starts from the original V4 weight."""
from ..v4_opsd128.dispatch import *
from . import train
def one(out,port,arm,material,short,pre=None):
    parent,uuid=init(out,port)
    assert arm in list("ABERH")
    assert read(train.OLD/'access02/status.json')[str(port)]['device']==uuid
    assert read(train.OLD/"probeB01_gpu/result/done.json")["updates"]==0
    assert material=="materials03"
    d=train.package(out,arm,short,uuid,train.NOTES)
    assert read(d/'bind.json')['budget']=={'batch':1,'limit':384}
    if not short:
        last=parent/pre
        check=read(last/'verified.json')
        assert check['steps']==1 and check['fit']==4 and check['dev']==4 and check['arm']==arm and check['teacher_unchanged'] and not check['empty'] and not check['truncated']
        assert check["grad_min"]>0 and check["delta_min"]>0 and check['init']!=check['final']
        assert read(last/'payload/bind.json')['uuid']==uuid
        for name in ("fit.jsonl","dev.jsonl"):
            assert rows(last/'payload'/name)==rows(d/name)[:4]
        for x in d.iterdir():
            if x.name not in {'bind.json','fit.jsonl','dev.jsonl'}:assert sha(x)==sha(last/'payload'/x.name)
    name=out.name+'_gpu'
    cmd=f'{ENV}OPSD_EXPECTED_CARD={uuid} {gpu.PY} -B -u gpu.py {gpu.BASE} {PARENT}'
    print('starting',port,name,arm,short,time.time(),flush=True)
    result=gpu.launch(port,name,{x.name:x for x in d.iterdir()},cmd)
    job=result.parent
    shutil.copytree(d,job/'payload')
    c=train.verify(job)
    if not short:
        assert c['step1']==check['step1']
        assert rows(job/'result/rollouts.jsonl')[:4]==rows(last/'result/rollouts.jsonl')
    dump(out/'verified.json',c)
    print('verified',c['arm'],c['steps'],c['final'],flush=True)
if __name__=='__main__':
    one(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5]=='short',*sys.argv[6:])
