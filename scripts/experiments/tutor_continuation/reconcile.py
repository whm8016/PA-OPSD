"""Identify numerical and semantic differences between live collection and matched replay."""
from .plan import *
import torch,math
from safetensors.torch import load_file
def run(o):
    b=o.parent;o.mkdir()
    tr=[r for k in [1,2,3] for r in rows(b/f'cycle0{k}/result/trace.jsonl')]
    controls=rows(b/'static01/result/trace.jsonl')
    samples=[x for k in [1,2,3] for x in read(b/f'cycle0{k}_in/live.json')]
    assert len(samples)==18
    base=b.parent/'tutor_transfer_20261216_r1/weights04/live/adapter_model.safetensors'
    files={'parent':base,'live':b/'weights03/live/adapter_model.safetensors'}
    for tag in read(b/'static01_in/manifest.json')['arms']:
        files[tag]=b/'weights04'/tag/'adapter_model.safetensors'
        if tag in ('replay','ce','first','shift'):assert read(b/f'static01_in/{tag}.json')==samples
    assert digest(base)==read(b/'cycle01_in/manifest.json')['parent']
    def vec(key):
        f=files[key];d=load_file(str(f),device='cpu')
        if key!='parent':assert digest(f)==read(f.parent.parent/(key+'_receipt.json'))['sha']
        return torch.cat([d[k].flatten() for k in sorted(d)]).double()
    start=vec('parent')
    live=vec('live')-start
    updates={}
    for tag in files:
        if tag=='parent':continue
        v=vec(tag)-start
        updates[tag]=dict(norm=float(v.norm()),distance=float((v-live).norm()),cosine=float(torch.nn.functional.cosine_similarity(v,live,dim=0)),hash=digest(files[tag]))
        assert -1.0000000001<=updates[tag]['cosine']<=1.0000000001
        if tag=='live':assert abs(updates[tag]['cosine']-1)<1e-9
        print(tag,*[round(x,7) for x in list(updates[tag].values())[:3]])
    replay=[r for r in controls if r['tag']=='replay']
    comparisons=[]
    for a,z in zip(tr,replay,strict=True):
        assert a['number']==z['number'] and a['arm']==z['arm']=='delta'
        assert [(u['i'],u['labels']) for u in a['rows']]==[(u['i'],u['labels']) for u in z['rows']]
        comparisons.append(dict(step=a['number'],loss_live=a['loss'],loss_replay=z['loss'],delta_live=a['delta'],delta_replay=z['delta'],
          identical=all(a[k]==z[k] for k in a if k!='tag')))
    print('identical steps',sum(x['identical'] for x in comparisons))
    write(o/'update.json',dict(updates=updates,comparisons=comparisons,max_err=max(x['err'] for x in tr+controls),
          max_shift=max(max(x['raw_shift'],x['clear_shift']) for x in tr+controls),min_delta=min(x['delta'] for x in tr+controls),
          max_delta=max(x['delta'] for x in tr+controls),steps=len(tr+controls)))
if __name__=='__main__':run(Path(sys.argv[1]))
