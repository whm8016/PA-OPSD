"""Read only completed per-arm outputs while the next adapter is running."""
from .panel import *
from ...skill_evolution.transfer import host,scp,opts
import ctypes,subprocess as sp,time,re
def run(out):
    assert not ctypes.windll.kernel32.GetConsoleWindow() and __debug__
    assert load(BASE/'check03/verified.json')['hidden']
    info=load(BASE/'full03/launch.json')
    assert info['dest']=='opsd-bupt/runs/evidence_gate_20261216_r1/full03' and info['pid'].isdigit()
    out.mkdir()
    m=load(BASE/'full_panel01/manifest.json')
    names=['paired_check.json','paired_pilot.jsonl','paired_dev.jsonl','config.json','plain_check.json','plain_pilot.jsonl','plain_dev.jsonl']
    cmd='set -e; cd '+info['dest']+'; if test -f result/paired_check.json && test -s result/paired_check.json; then cd result; sha256sum '+' '.join(names)+'; elif kill -0 '+info['pid']+' 2>/dev/null; then echo LIVE; else echo MISSING; fi'
    for i in range(60):
        try:
            p=sp.run(['ssh',*opts,'-p','21592',host,cmd],creationflags=sp.CREATE_NO_WINDOW,capture_output=True,timeout=30)
        except sp.TimeoutExpired:
            print(i,'read timeout');continue
        if p.returncode:time.sleep(10);continue
        lines=p.stdout.decode('utf8').strip().splitlines()
        print(i,lines,flush=True)
        if lines==['LIVE']:time.sleep(15);continue
        assert len(lines)==len(names)
        for line,name in zip(lines,names,strict=True):
            a,b=line.split()
            assert b==name and re.fullmatch('[0-9a-f]{64}',a)
            scp(host+':'+info['dest']+'/result/'+name,str(out/name))
            assert sha(out/name)==a
        assert load(out/names[0])['weight']==m['models']['paired']['sha']
        assert read(out/names[1])==read(out/names[2])[:4] and len(read(out/names[2]))==140
        assert load(out/names[3])['input']==sha(BASE/'full_panel01/manifest.json')
        assert load(out/names[4])['weight']==m['models']['plain']['sha']
        assert read(out/names[5])==read(out/names[6])[:4] and len(read(out/names[6]))==140
        save(out/'done.json',dict(stage='full03',api=0,hashes={n:sha(out/n) for n in names}))
        return
    raise TimeoutError('No completed first arm')
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,sys.argv[2]],creationflags=sp.CREATE_NO_WINDOW).returncode)
    run(BASE/sys.argv[1])
