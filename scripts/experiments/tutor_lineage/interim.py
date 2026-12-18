"""Read only finished arm files while the other arms train. Compare against the final tar later."""
import sys,ctypes,subprocess as sp
from pathlib import Path
from ..skill_evolution.transfer import ssh,host,scp
from ..tutor_repair.task import read,write,rows,digest

def run(dest,arm):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert arm in ['live','frozen','once','plain']
    o=dest.parent
    assert o.name=='tutor_lineage_20261216_r1'
    launch=read(o/'fit01/launch.json')
    assert launch['dest']=='opsd-bupt/runs/'+o.name+'/fit01'
    files=[arm+'3_dev.jsonl']+[arm+str(k)+'_pairs.json' for k in (1,2,3)]
    folder=launch['dest']+'/result/'
    cmd='set -e; cd '+folder+'; test "$(wc -l < '+files[0]+')" = 140; sha256sum '+' '.join(files)
    hashes={l.split()[1]:l.split()[0] for l in ssh(cmd).strip().splitlines()}
    assert set(hashes)==set(files)
    dest.mkdir()
    for f in files:
        scp(host+':'+folder+f,str(dest/f))
        assert digest(dest/f)==hashes[f]
    write(dest/'hashes.json',hashes)
    assert len(rows(dest/files[0]))==140
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        z=sp.run([sys.executable,'-B','-X','utf8','-u','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,capture_output=True)
        print((z.stdout+z.stderr).decode('utf8','replace')[-1000:])
        sys.exit(z.returncode)
    run(Path(sys.argv[1]),sys.argv[2])
