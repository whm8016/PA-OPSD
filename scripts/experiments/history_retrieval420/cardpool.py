"""Prepare only public histories. Leave all gold and edited answers out."""
from . import embed
from .embed import H,fields,stem,Path,rows,lines,textsha,dump,sha
from ..clean420 import read
import numpy as np
import json
D=Path("outputs/pa_opsd/card_rank_20261222_r1")
V=D.parent/'minimal420_20261222_r1'
SRC=V/'ready01/inputs'
E=embed.BASE/'embed01'
def run(fn):
    embed.BASE=D
    embed.run(fn)
def prepare(out):
    panel=[]
    for name,n in [('sft420',420),('dev',140)]:
        p=SRC/(name+'.jsonl')
        assert sha(p)==read(SRC/'manifest.json')['hashes'][name]
        for i,r in enumerate(rows(p),1):
            msg=r['public'][1]['content']
            now,card=msg.removeprefix('当前题\n').split('\n学情记录\n')
            panel.append(dict(split=name,i=i,id=r['id'],now=now,card=json.loads(card.splitlines()[0])))
        assert i==n
    assert len({r['id'].split('||')[0] for r in panel})==560
    keys={r['id'] for r in panel}
    hist={k:h['history_info'] for h in rows(H) if (k:=str(h['uid'])+'||'+textsha(h['question_info'])) in keys}
    for r in panel:
        assert r['id'].split('||')[1]==textsha(r['now'])
        r['past']=hist[r['id']]
        assert len(r['past'])==199
    lines(out/'public.jsonl',panel)
    lines(out/'manifest.jsonl',({k:r[k] for k in ('i','id','split')}for r in panel))
    assert sha(H)==read(E/'config.json')['history']
    assert sha(E/'stems.jsonl')==read(E/'status.json')['stems'] and sha(E/'vectors.npy')==read(E/'status.json')['sha']
    cached=set(rows(E/'stems.jsonl'))
    missing=sorted({stem(t) for r in panel for t in [r['now']]+r['past']}-cached,key=lambda x:(len(x),x))
    lines(out/'extra.jsonl',missing)
    print('New stems',len(missing),flush=True)
    dump(out/'config.json',dict(model=embed.REV,source=sha(H),code=sha(Path(__file__)),manifest=sha(SRC/'manifest.json'),device='cpu'))
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(6)
    assert sha(embed.MODEL/'model.safetensors')==embed.CHECK
    tok=AutoTokenizer.from_pretrained(str(embed.MODEL),local_files_only=True)
    model=AutoModel.from_pretrained(str(embed.MODEL),local_files_only=True,use_safetensors=True).eval().cpu()
    vecs=[]
    with torch.inference_mode():
        for i in range(0,len(missing),64):
            b=tok(missing[i:i+64],padding=True,truncation=False,return_tensors='pt')
            assert b['input_ids'].shape[1]<=512
            vecs.extend(torch.nn.functional.normalize(model(**b).last_hidden_state[:,0], dim=-1).numpy())
    np.save(out/'extra.npy',np.asarray(vecs))
    print('complete')
    return dict(hashes={p.name:sha(p)for p in out.glob('*')if p.name!='log.txt'},new=len(vecs))
if __name__=='__main__':run(prepare)
