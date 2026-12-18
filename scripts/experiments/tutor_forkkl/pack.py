"""Lossless byte-plane delta archive, validated against remote SHA-256 before acceptance."""
import hashlib,ctypes,subprocess as sp,sys,shutil,json
from pathlib import Path
import numpy as np,zstandard as zs
from ..skill_evolution.transfer import host,opts
from ..tutor_repair.task import read,write,digest
ROOT=Path('outputs/pa_opsd/tutor_lineage_20261216_r1/weights01/live3/adapter_model.safetensors')
def sha(x):return hashlib.sha256(x).hexdigest()
def pack(parent,model):
    a,b=[np.frombuffer(x,dtype='<u4') for x in (parent,model)]
    assert a.shape==b.shape
    c=zs.ZstdCompressor(5)
    def compress(t):return c.compress(t.view('uint8').reshape(-1,4).T.tobytes())
    return min((b'D'+compress(b-a),b'X'+compress(b^a)),key=len)
def unpack(parent,archive):
    a=np.frombuffer(parent,dtype='<u4')
    assert archive[0:1] in (b'D',b'X')
    delta=zs.ZstdDecompressor().decompress(archive[1:],max_output_size=len(parent))
    assert len(delta)==len(parent)
    b=np.frombuffer(delta,dtype='uint8').reshape(4,-1).T.copy().view('<u4').ravel()
    return (a+b if archive[:1]==b'D' else a^b).tobytes()
def pull(o,stage):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    b=o.parent;d=b/stage/'result';m=read(b/(stage+'_in')/'manifest.json')
    assert b.name=='tutor_forkkl_20261217_r1' and m['stage']==stage and stage in ['fit02','fit03','fit04','fit05']
    assert read(b/'access01/checked.json')['port']==21592 and host.endswith('@10.160.17.102')
    parent=ROOT.read_bytes();assert sha(parent)==m['parent']
    assert read(b/stage/'returned.json')['rc']=='0'
    o.mkdir();meta={}
    for tag in m['arms']:
        assert tag in ('full','fixed','live')
        h=read(d/(tag+'_receipt.json'))['sha']
        src='opsd-bupt/runs/'+b.name+'/'+stage+'/result/'+tag+'/adapter_model.safetensors'
        r=sp.run(['ssh',*opts,'-p','21592',host,'cat '+src],stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=sp.PIPE,creationflags=sp.CREATE_NO_WINDOW,timeout=480)
        assert r.returncode==0 and sha(r.stdout)==h
        data=pack(parent,r.stdout);assert unpack(parent,data)==r.stdout
        assert shutil.disk_usage(o).free>len(data)+12000000
        dest=o/(tag+'.delta.zst')
        with dest.open('xb') as file:file.write(data)
        assert sha(unpack(parent,dest.read_bytes()))==h
        meta[tag]=dict(model=h,archive=digest(dest),size=len(data))
        write(o/(tag+'.json'),meta[tag]);print(tag,meta[tag],flush=True)
    write(o/'passed.json',dict(parent=m['parent'],arms=meta))
def restore(path,out):
    a=read(path.with_suffix('').with_suffix('.json'));parent=ROOT.read_bytes()
    assert sha(parent)==read(path.parent/'passed.json')['parent'] and digest(path)==a['archive']
    data=unpack(parent,path.read_bytes());assert sha(data)==a['model']
    with out.open('xb') as f:f.write(data)
    assert digest(out)==a['model']
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        with Path(sys.argv[2]+'.worker.log').open('x',encoding='utf8') as out:
            sys.exit(sp.run([sys.executable,'-B','-X','utf8','-m',__spec__.name,*sys.argv[2:]],stdout=out,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW).returncode)
    elif sys.argv[1]=='restore':restore(Path(sys.argv[2]),Path(sys.argv[3]))
    else:pull(Path(sys.argv[1]),sys.argv[2])
