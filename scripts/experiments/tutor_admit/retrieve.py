"""Keep adapters in the per-user OPSD output cache. Never replace a previous attempt."""
from .dk import main
from .plan import *
from ..skill_evolution.transfer import host,ssh,scp
import os,ctypes,math
import numpy as np
from safetensors.numpy import load_file
def run(o,stage):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    b=o.parent;folder=b/stage
    assert b.name=='tutor_admit_20261217_r1' and re.fullmatch('(cycle|short)[0-9]{2}',stage)
    assert host.endswith('@10.160.17.102') and read(b/'access01/checked.json')['port']==21592
    assert read(b/(('recheck_' if stage.startswith('short') else 'audit_')+stage)/'ok.json')['passed']
    root=b/'weights'
    assert root.resolve()==(Path(os.environ['LOCALAPPDATA'])/'OPSD/outputs/pa_opsd'/b.name/'weights').resolve()
    arms=read(b/(stage+'_in')/'manifest.json')['arms']
    assert shutil.disk_usage(root.resolve()).free>len(arms)*85000000
    dst=read(folder/'launch.json')['dest'];assert dst=='opsd-bupt/runs/'+b.name+'/'+stage
    o.mkdir();target=root/o.name;target.mkdir()
    parent=load_file(PRE/'weights01/live3/adapter_model.safetensors')
    for name in arms:
        assert name in ('live','fixed','once','perm')
        where=dst+'/result/'+name
        dest=target/name;dest.mkdir()
        rec=read(folder/'result'/(name+'_receipt.json'));files=['adapter_model.safetensors','adapter_config.json']
        raw=ssh('set -e; cd '+where+'; sha256sum '+' '.join(files))
        expected={z.split()[1]:z.split()[0] for z in raw.splitlines()}
        assert expected[files[0]]==rec['sha']
        for file in files:
            scp(host+':'+where+'/'+file,str(dest/file))
            assert digest(dest/file)==expected[file]
        vals=load_file(dest/files[0])
        assert len(vals)==392 and vals.keys()==parent.keys()
        changes=[float(np.linalg.norm(vals[k].astype(np.float64)-parent[k])) for k in vals]
        assert all(v>0 and math.isfinite(v) for v in changes)
        r=dict(name=name,stage=stage,files=expected,changed=len(changes),delta_from_live3=math.sqrt(sum(v*v for v in changes)),path=str(dest.resolve()))
        add(o/'downloads.jsonl',r);print(r,flush=True)
    write(o/'done.json',dict(n=len(arms),passed=True,sha=digest(o/'downloads.jsonl')))
if __name__=='__main__':main(run)
