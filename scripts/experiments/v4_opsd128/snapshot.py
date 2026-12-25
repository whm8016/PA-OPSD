"""Read only the immutable training trace once generation starts. No extra GPU calls."""
import sys,ctypes,concurrent.futures
from .dispatch import *
from ..raw_v4_420.access import transit
from statistics import mean
from . import train
def fetch(out,arm):
    root=out.parent
    name=arm+'_full01'
    job=root/(name+'_gpu')
    config=read(job/'config.json')
    uuid,port=config['uuid'],config['port']
    assert read(root/'access02/status.json')[str(port)]['device']==uuid
    target=out/arm;target.mkdir()
    ssh,scp=transit(port)
    remote_folder="opsd-bupt/runs/"+root.name+"/"+job.name
    files=['initial.json','rollouts.jsonl','steps.jsonl','reload.jsonl']
    names=' '.join(files+['adapter/adapter_model.safetensors'])
    log=ssh(f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
cd {remote_folder}
echo '{sha(job/'input.tgz')}  input.tgz' | sha256sum -c -
cd result
test "$(wc -l < steps.jsonl)" = 32
test "$(wc -l < rollouts.jsonl)" = 128
sha256sum {names}""")
    (target/'remote.txt').write_text(log,encoding='utf8')
    hashes={s.split()[1]:s.split()[0] for s in log.splitlines()[1:]}
    for k in files:
        scp(gpu.host+':'+remote_folder+'/result/'+k,target/k)
        assert sha(target/k)==hashes[k]
    init=read(target/'initial.json'); last,=rows(target/'reload.jsonl')
    assert init['teacher']==V4_SHA and last['logits_equal'] and last['erased_and_restored']
    assert init['weights_sha256']!=last['fingerprint']['weights_sha256']
    steps=rows(target/'steps.jsonl');trace=rows(target/'rollouts.jsonl')
    assert len(steps)==32 and len(trace)==128
    assert all(r['grad']>0 and r['updated'] and r['logit_delta']>0 and r['batch']==i+1 and r['seed']==42+i*4 and r['lr']==5e-5 for i,r in enumerate(steps))
    if arm!='A':assert all(r['teacher_logits_equal'] for r in steps)
    assert trace[:4]==rows(root/(arm+'_short01_gpu/result/rollouts.jsonl'))
    assert steps[0]['first_fingerprint']['weights_sha256']==read(root/(arm+'_short01/verified.json'))['step1']
    refs=rows(root/'materials03/fit.jsonl')
    for x,v in zip(trace,refs,strict=True):
        p=prompt(v['public']);assert x['prompt']==p and x['id']==v['id'] and x['gold']==v['full']
        assert x['student_offset']==len(p)-1 and x['input_shift_verified']
        assert max(x['ce_gradient'])>0 and x['ce_weight']==(1 if arm=='A' else .5)
        if arm!='A':
            t=prompt(v['teachers'][arm])
            assert t==x['teacher'] and x['teacher_offset']==len(t)-1 and x['kl_range']==[0,len(x['tokens'])]
            assert x['kl_weight']==.5 and x['kl_error_abs']<=x['kl_floor']+.012*x['kl_expected_norm']
    vals=[x['kl'] for x in trace if x['kl'] is not None]
    stats=dict(arm=arm,n=len(trace),steps=len(steps),first_step_replayed=True,teacher=init['teacher'],initial=init['weights_sha256'],final=last['fingerprint']['weights_sha256'],
        ce_tokens=sum(len(x['gold']) for x in trace),mean_ce=mean(x['ce'] for x in trace),kl_tokens=sum(len(x['tokens'] or []) for x in trace),mean_kl=mean(vals) if vals else None,
        grad_min=min(x['grad'] for x in steps),grad_max=max(x['grad'] for x in steps),
        kl_live=sum(x.get('kl_expected_norm',0)>x.get('kl_floor',0) for x in trace),teacher_checks=sum(bool(x['teacher_logits_equal']) for x in steps),
        rollout_limit=sum(bool(x['tokens']) and x['tokens'][-1] not in init['stops'] for x in trace),
        hashes=hashes,api=0)
    assert stats['ce_tokens']==21153
    dump(target/'verified.json',stats)
    return stats

def main(out,arms):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    dump(out/'config.json',dict(arms=arms,entry=sha(Path(__file__)),port_pin=sha(out.parent/'access02/status.json'),mode='read-only'))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        vals=list(pool.map(lambda a:fetch(out,a),arms))
    assert len({x['initial'] for x in vals})==1 and len({x['final'] for x in vals})==len(arms)
    dump(out/'verified.json',dict(zip(arms,vals)))
    print(vals,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
