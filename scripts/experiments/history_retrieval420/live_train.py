"""Paired SFT protocol. Use private smoke weights only for checks. Reset for formal."""
from .live_gpu import ROOT,OLD,BASE,PY,FOLDER,device,transit,launch,rows,dump,read,sha
from pathlib import Path
import sys,time,ctypes,subprocess

def verify(p,d,smoke):
    receipt=read(p/'receipt.json')
    n=4 if smoke else 420
    m=4 if smoke else 140
    cfg=read(p/'config.json')
    steps=rows(p/'steps.jsonl')
    y=rows(p/'generate/responses.jsonl')
    train=rows(d/'sft420.jsonl')[:n]
    dev=rows(d/'dev.jsonl')[:m]
    assert cfg['ids']==[r['id'] for r in train] and cfg['dev']==[r['id'] for r in dev]
    assert cfg['arm']=='sft420' and cfg['lr']==5e-5 and cfg['batch']==4 and cfg['seed']==42
    assert cfg['pin']==sha(d/'manifest.json') and cfg['entry']==sha(d/'runner.py')
    assert receipt['updates']==len(steps)==n//4 and receipt['reload'] and receipt['responses']==m
    assert all(s['updated'] and s['base_equal'] and s['grad']>0 and s['logit_delta']>0 and min(s['direct_grad'])>0 for s in steps)
    assert steps[0]['lora_delta']>0
    limits={k:(a,b) for k,a,b in read(d/'lengths.json')}
    assert sum(s['tokens'] for s in steps)==sum(limits[r['id']][1] for r in train)
    assert len(y)==m and all(r['id']==t['id'] and len(r['prompt'])==limits[t['id']][0] and len(r['tokens'])<=192 and t['prediction']==r['prediction'] for r,t in zip(y,dev,strict=True))
    z=rows(p/'rollouts.jsonl')
    assert len(z)==n and all(r['id']==t['id'] and (len(r['prompt']),len(r['tokens']))==limits[t['id']] and r['tokens'][-1]==151645 for r,t in zip(z,train,strict=True))
    assert all(len(s['direct_grad'])==len(z[i*4]['tokens']) for i,s in enumerate(steps))
    if smoke:assert not receipt['empty']
    dump(p.parent/'verified.json',dict(n=n,steps=n//4,dev=m,empty=receipt['empty'],sha=sha(p/'adapter/adapter_model.safetensors'),
        min_direct=min(min(s['direct_grad']) for s in steps),grad=steps[0]['grad'],first_change=steps[0]['lora_delta'],
        peak=max(s['peak'] for s in steps),tokens=sum(s['tokens'] for s in steps)))

def go(port,arm,tag,pack):
    d=ROOT/pack/arm
    key=read(d.parent/'verified.json')[arm]
    assert sha(d/'runner.py')==key['code'] and sha(d/'manifest.json')==key['manifest']
    for k,v in read(d/'manifest.json')['hashes'].items():assert sha(d/(k+'.jsonl'))==v
    assert key['budget']==69574 and read(d/'revision.json')['i']==391
    files={p.name:p for p in [d/'runner.py',d/'sft420.jsonl',d/'dev.jsonl',d/'manifest.json']}
    prefix=tag+'_'+arm
    for mode in ['smoke','formal']:
        name=prefix+'_'+mode
        cmd=f'{PY} -B -u runner.py --model {BASE} --pin {OLD}/pin --inputs . --arm sft420 --mode {mode} --seed 42 --out result'
        if mode=='formal':
            prev=ROOT/(prefix+'_smoke')
            assert read(prev/'verified.json')['steps']==1
            cmd+=f' --previous ../{prefix}_smoke/result'
        if (ROOT/name/'transfer.json').exists():
            p=ROOT/name/'result'
        else:p=launch(port,name,files,cmd)
        verify(p,d,mode=='smoke')
        print(read(p.parent/'verified.json'),flush=True)

def idle(port,path):
    ssh,_=transit(port)
    observations=[]
    for i in range(2):
        time.sleep(10)
        cmd=f"""nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u $(id -un) -o comm= |grep -E '^(python[0-9.]*|flock|accelerate|torchrun)$' || true
flock -n "$HOME/opsd-bupt/experiment-{device(port)}.lock" true || echo locked"""
        snap=ssh(cmd).strip()
        observations.append(snap)
    dump(path/'idle.json',dict(observations=observations,released=False))
    if all(len(s.splitlines())==1 and s.startswith(device(port)) and
           int(s.split(',')[1])>20500 and int(s.split(',')[2])==0 for s in observations):
        from ..tutor_loss20 import idle as notify
        notify.PORT=port
        notify.notify(path)

if __name__=='__main__':
    port=int(sys.argv[1]);tag=sys.argv[2];pack=sys.argv[3];prev=sys.argv[4]
    out=ROOT/('queue_'+tag+'_'+str(port));out.mkdir()
    dump(out/'lane.json',dict(previous=prev,arms=sys.argv[5:],port=port,device=device(port),entry=sha(Path(__file__)),console=bool(ctypes.windll.kernel32.GetConsoleWindow())))
    while not (ROOT/prev/'verified.json').exists():
        if (ROOT/prev/'progress.log').exists() and 'DONE ' in (ROOT/prev/'progress.log').read_text() and 'DONE 0' not in (ROOT/prev/'progress.log').read_text(): raise RuntimeError('preceding job failed')
        time.sleep(10)
    for arm in sys.argv[5:]:go(port,arm,tag,pack)
    idle(port,out)
