"""Fetch closed files only, verify SHA256, keep partial attempts separate."""
from pathlib import Path
import sys,ctypes,subprocess as sp,shutil,hashlib,re,datetime
from ..skill_evolution.transfer import ssh,scp,host
from ..tutor_repair.task import read,write,add

def hashfile(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def run(o,stage,dest,names):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert o.name=='tutor_continuation_20261216_r1' and re.fullmatch(r'(cycle|static)[0-9]{2}',stage)
    folder=o/stage
    launch=read(folder/'launch.json')
    assert launch['dest']=='opsd-bupt/runs/'+o.name+'/'+stage
    assert read(o/'access01/checked.json')['port']==21592 and host.endswith('@10.160.17.102')
    assert all(re.fullmatch('(ce|first|live|shift|once|replay|frozen|shuffled)',t) for t in names)
    assert shutil.disk_usage(o.resolve()).free>len(names)*82000000
    dest.mkdir()
    for t in names:
        rel=t+'/adapter_model.safetensors'
        receipt=t+'_receipt.json'
        where=launch['dest']+'/result/'
        msg=ssh('set -e; cd '+where+'; sha256sum '+receipt+' '+rel)
        hashes={line.split()[1]:line.split()[0] for line in msg.strip().splitlines()}
        (dest/t).mkdir()
        for file in [receipt,rel]:
            f=dest/file
            scp(host+':'+where+file,str(f))
            assert hashfile(f)==hashes[file]
        assert read(dest/receipt)['sha']==hashes[rel]
        if (folder/'returned.json').exists():assert hashfile(folder/'result'/receipt)==hashes[receipt]
        for n in ['adapter_config.json','README.md']:
            shutil.copyfile(folder/'result'/t/n,dest/t/n)
            assert hashfile(folder/'result'/t/n)==hashfile(dest/t/n)
        add(dest/'download.jsonl',dict(time=datetime.datetime.now().astimezone().isoformat(),run=stage,tag=t,sha=hashes[rel]))
        print(t,hashes[rel],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        sys.exit(sp.run([sys.executable,'-B','-X','utf8','-u','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW).returncode)
    out=Path(sys.argv[1])
    run(out.parent,sys.argv[2],out,sys.argv[3:])
