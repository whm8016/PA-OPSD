"""Read only completed per-arm outputs while the next adapter is running."""
from .pack import *
from ...skill_evolution.transfer import host,scp,opts
import ctypes,subprocess as sp,time,re
def run(out):
    assert not ctypes.windll.kernel32.GetConsoleWindow() and __debug__
    assert load(BASE/'check03/verified.json')['hidden']
    info=load(BASE/'full01/launch.json')
    assert info['dest']=='opsd-bupt/runs/time_binding_20261216_r1/full01' and info['pid'].isdigit()
    out.mkdir()
    m=load(BASE/'full_panel01/manifest.json')
    names=['fixed_check.json','fixed_pilot.jsonl','fixed_dev.jsonl','config.json']
    cmd='set -e; cd '+info['dest']+'; if test -f result/fixed_check.json && test -s result/fixed_check.json; then cd result; sha256sum '+' '.join(names)+'; elif kill -0 '+info['pid']+' 2>/dev/null; then echo LIVE; else echo MISSING; fi'
    for i in range(60):
        try:
            p=sp.run(['ssh',*opts,'-p','21592',host,cmd],creationflags=sp.CREATE_NO_WINDOW,capture_output=True,timeout=30)
        except sp.TimeoutExpired:
            print(i,'read timeout');continue
        if p.returncode:time.sleep(10);continue
        lines=p.stdout.decode('utf8').strip().splitlines()
        print(i,lines,flush=True)
        if lines==['LIVE']:time.sleep(15);continue
        assert len(lines)==4
        for line,name in zip(lines,names,strict=True):
            a,b=line.split()
            assert b==name and re.fullmatch('[0-9a-f]{64}',a)
            scp(host+':'+info['dest']+'/result/'+name,str(out/name))
            assert sha(out/name)==a
        assert load(out/names[0])['weight']==m['models']['fixed']['sha']
        assert read(out/names[1])==read(out/names[2])[:4] and len(read(out/names[2]))==140
        assert load(out/names[3])['input']==sha(BASE/'full_panel01/manifest.json')
        save(out/'done.json',dict(stage='full01',api=0,hashes={n:sha(out/n) for n in names}))
        return
    raise TimeoutError('No completed first arm')
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,sys.argv[2]],creationflags=sp.CREATE_NO_WINDOW).returncode)
    run(BASE/sys.argv[1])
