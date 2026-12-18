from pathlib import Path
import sys
from ..tutor_repair.task import rows,read,digest,write
def receipt(folder,code=True):
    r=read(folder/'returned.json')
    assert r['rc']=='0' and digest(folder/'return.tar')==r['sha']
    f=folder/'result'
    info=read(f/'done.json')
    assert all(digest(f/k)==v for k,v in info['hashes'].items())
    cfg=read(f/'config.json')
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert cfg['parent']=='d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0'
    assert cfg['input']==digest(folder.parent/'panel01/manifest.json')
    assert cfg['code'][0]==digest(folder/'engine.py') and cfg['seed']==1216
    if code:
        a=read(f/'setup.json')
        assert a['entry']==digest(Path(__file__).with_name('learn.py'))
        assert a['skill']==digest(Path(__file__).with_name('skill.py'))
        assert a['lr']==cfg['lr']==2e-5 and a['bs']==cfg['generation_batch']==16
        assert a['source']==digest(folder.parent/'capture01/result/parent_train.jsonl')
    return f

def short(dest,stage):
    dest.mkdir()
    o=dest.parent
    b=receipt(o/'capture01',False)
    s=receipt(o/stage)
    st=rows(s/'steps.jsonl')
    assert len(st)==1
    t=st[0]
    assert 0<t['grad_norm'] and t['err']<2e-6 and t['shift']<2.5
    assert all(r[k]>0 for r,k in zip(t['direct'],t['loc'],strict=True))
    rec=read(s/'live1_receipt.json')
    assert rec['frozen_equal'] and rec['effective']>0 and rec['steps']==1
    assert rec['sha']!=read(s/'setup.json')['base']
    assert len(read(s/'short_claims.json'))==24
    assert len(rows(s/'short_train.jsonl'))==8
    v=rows(s/'short_dev.jsonl')
    assert len(v)==16
    p=rows(b/'parent_dev.jsonl')[:16]
    assert [(r['id'],r['prompt']) for r in p]==[(r['id'],r['prompt']) for r in v]
    d=dict(before=t['loss'],after=t['after'],err=t['err'],shift=t['shift'],grad=t['grad_norm'],
           gap=t['paired'],after_gap=t['paired_after'],direct=[r[k] for r,k in zip(t['direct'],t['loc'])],
           changed=sum(a['tokens']!=r['tokens'] for a,r in zip(p,v)),**rec)
    write(dest/'short.json',d)
    print(d)
if __name__=='__main__':short(Path(sys.argv[1]),sys.argv[2])
