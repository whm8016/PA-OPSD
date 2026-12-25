"""Recheck returned bytes, the training traces, and the per-learner measures locally."""
from pathlib import Path, PurePosixPath
from collections import Counter
import tarfile, hashlib, sys, math
from .train import sha,read,rows,dump,PIN


def contents(path):
    result={}
    with tarfile.open(path,'r|gz') as fd:
        for item in fd:
            key=PurePosixPath(item.name)
            assert not key.is_absolute() and '..' not in key.parts
            if item.isdir():
                continue
            assert item.isfile() and item.name not in result
            stream=fd.extractfile(item)
            h=hashlib.sha256()
            for buf in iter(lambda:stream.read(2**20),b''):
                h.update(buf)
            result[item.name]=h.hexdigest()
    return result


def job_info(root,job):
    cfg=read(job/'config.json')
    conn=read(root/'access02/status.json')[str(cfg['port'])]
    assert conn['device']==cfg['uuid'] and cfg['hidden'] and cfg['flags']==134217728
    xfer=read(job/'transfer.json')
    assert xfer['port']==cfg['port'] and xfer['sha']==sha(job/'return.tgz')
    assert 'AUTO_POWEROFF=0' in (job/'run.sh').read_text('utf8')
    sent=contents(job/'input.tgz')
    assert sent==dict(cfg['files'],**{'run.sh':sha(job/'run.sh')})
    returned=contents(job/'return.tgz')
    assert returned=={'result/'+p.relative_to(job/'result').as_posix():sha(p)
                      for p in (job/'result').rglob('*') if p.is_file()}
    name=job.name[:-4]
    launch=read(root/name/'launch.json')
    assert launch['console'] is False
    client='recoverB01' if name=='probeB01' else name
    assert (root/client/'exit.txt').read_text().strip()=='0'
    done=read(job/'result/done.json')
    info=dict(port=cfg['port'],input=sha(job/'input.tgz'),output=xfer['sha'],files=returned,
              stage=name,client=client,start=launch['time'],seconds=done.get('seconds'))
    if not (job/'verified.json').exists():
        assert done['updates']==0
        assert done.get('adapter',done.get('parent'))==PIN
        info['updates']=0
        return info
    receipt=read(job/'verified.json')
    assert receipt==read(root/name/'verified.json')
    assert done['parent']==receipt['parent']==PIN
    assert done['seed']==42 and done['deterministic'] and not done['api']
    assert done['final']['weights_sha256']==receipt['final']!=receipt['init']
    assert done['initial']['weights_sha256']==receipt['init']
    assert receipt['reloaded'] and receipt['teacher_unchanged']
    assert len(done['norms'])==receipt['modules']==196
    norms=[y['frobenius'] for y in done['norms'].values()]
    assert all(0<x<math.inf for x in norms)
    assert done['params']==392 and done['final']['numel']==20185088
    for f,h in receipt['artifacts'].items():assert returned['result/'+f]==h
    assert receipt['budget']==dict(batch=1,limit=384)
    assert (receipt['steps'],receipt['fit'],receipt['dev'])==((1,4,4) if receipt['short'] else (32,128,140))
    arm=receipt['arm']
    steps=rows(job/'result/steps.jsonl')
    assert len(steps)==receipt['steps']
    for i,s in enumerate(steps):
        assert s['updated'] and s['grad']>0 and s['lr']==5e-5 and s['seed']==42+i*4
        assert s['teacher_logits_equal'] is (None if arm=='A' else True)
    assert steps[0]['first_fingerprint']['weights_sha256']==receipt['step1']
    if not receipt['short']:
        assert receipt['step1']==read(root/(arm+'_short01/verified.json'))['step1']
        assert receipt['ce_tokens']==21153
        for snapshot in root.glob('trace*/verified.json'):
            item=read(snapshot).get(arm)
            if item:
                assert item['final']==receipt['final']
                assert all(returned['result/'+k]==h for k,h in item['hashes'].items())
                info['early']=str(snapshot.parent.name)
    samples=rows(job/'result/rollouts.jsonl')
    assert len(samples)==receipt['fit']
    assert all(x['keep']==[1]*len(x['gold']) and x['gold'][-1]==151645 and
               x['student_offset']==len(x['prompt'])-1 and x['input_shift_verified'] for x in samples)
    assert all(len(x['ce_gradient'])==len(x['gold']) and max(x['ce_gradient'])>0 for x in samples)
    if arm!='A':
        assert all(x['teacher_offset']==len(x['teacher'])-1 and x['kl_range']==[0,len(x['tokens'])] and
                   x['kl_error_abs']<=.012*x['kl_expected_norm']+x['kl_floor'] for x in samples)
    info.update(arm=arm,updates=len(steps),ce=receipt['ce_tokens'],kl=receipt['kl_tokens'],
                init=receipt['init'],final=receipt['final'],student=receipt['adapter'],
                active_kl_people=sum(x['kl_expected_norm']>x['kl_floor'] for x in samples if x['kl'] is not None),
                grad_min=receipt['grad_min'],logit_delta_min=receipt['delta_min'],
                lora_min=min(norms),lora_norm=math.sqrt(sum(n*n for n in norms)),modules_changed=len(norms),
                readouts=receipt['dev'],eos=receipt['eos'],empty=receipt['empty'],cut=receipt['truncated'])
    return info


def main(out,mode):
    assert mode in ('partial','final') and __debug__
    root=out.parent
    records={}
    for receipt in sorted(root.glob('*_gpu/transfer.json')):
        folder=receipt.parent
        if not (folder/'result/done.json').exists(): continue
        if mode=='partial' and not (root/folder.name[:-4]/'exit.txt').exists() and folder.name!='probeB01_gpu':
            continue
        records[folder.name]=job_info(root,folder)
        print(folder.name,'verified',flush=True)
    train=[v for v in records.values() if v['updates']>0]
    assert len(set(v['init'] for v in train))==1 and len(set(v['final'] for v in train))==len(train)
    counts=Counter(x['updates'] for x in records.values())
    if mode=='final':
        assert counts[1]==counts[32]==5
        assert {k.parent.name for k in root.glob('*_gpu/config.json')}==set(records)
        assert all((q.parent/'exit.txt').read_text().strip()=='0' and read(q)==read(q.parent/'verified.json')
                   for q in root.glob('lane*/plan.json'))
        assert any(k.startswith('replay') for k in records) and any(k.startswith('natural') for k in records)
    report=dict(mode=mode,n=len(records),counts=counts,records=records,api=0,entry=sha(Path(__file__)))
    dump(out/'verified.json',report)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
