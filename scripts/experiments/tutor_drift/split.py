"""Ablate the common output shift. Estimates come only from the training side."""
import sys,torch
from pathlib import Path
from ..tutor_handoff.pack import rows,dump,load,write,digest
from .cv import subset,SEEDS,ARMS,readout,load_file,save_file
from .score import measures

def offsets(train,test,A,B):
    start=(train['lens'].cumsum(0)-train['lens'])[::3]
    center=train['h'][start].mean(0)
    bias=(center@A)@B
    ref=(train['h']@A)@B
    scale=(ref-bias).norm()/ref.norm()
    assert scale>0 and torch.isclose((ref*scale).norm(),(ref-bias).norm(),rtol=.00001)
    full=(test['h']@A)@B
    shifts={'base':torch.zeros_like(full),'full':full,'centered':full-bias,'bias':bias.expand_as(full),'scaled':full*scale}
    assert torch.allclose(full,shifts['centered']+shifts['bias'],atol=1e-5)
    return shifts,center,bias,scale

def run(root,src,out):
    torch.set_num_threads(3);out.mkdir()
    receipt=load(src/'done.json')
    assert not receipt['short']
    for file,h in receipt['files'].items():assert digest(src/file)==h
    data=rows(root.parent/'tutor_replay_20261216_r1/input01/train.jsonl')
    file=next(Path(f) for f in receipt['hashes'] if f.endswith('train.safetensors'))
    assert digest(file)==receipt['hashes'][str(file)]
    t=load_file(file)
    result=[];effects=[];stored={}
    for fold in range(5):
        d=src/f'fold{fold}';ix=load(d/'index.json')
        train,held=[subset(t,ix[s],torch.tensor(ix['active'])) for s in ['train','held']]
        for seed in SEEDS:
            for arm in ARMS:
                w=load_file(d/f'{seed}_{arm}.safetensors')
                assert torch.equal(w['vocab'],train['vocab'])
                shifts,center,bias,scale=offsets(train,held,w['A'],w['B'])
                stored[f'mu{fold}']=center
                stored[f'b{fold}_{seed}_{arm}']=bias
                scores={k:readout(held,v) for k,v in shifts.items()}
                old=load(d/f'{seed}_{arm}.json')['epochs'][-1]['held']
                assert scores['full'][1].tolist()==old['top']
                assert (scores['full'][0]-torch.tensor(old['mean'])).abs().max()<1e-5
                for i,j in enumerate(ix['held']):
                    row=data[j];base=scores['base'][0][i].tolist()
                    z={};top={}
                    for k,(s,y) in scores.items():
                        top[k]=int(y[i]);z[k]=measures(s[i].tolist(),base,top[k],row['edits'])
                        result.append(dict(fold=fold,seed=seed,j=j,q=row['q'],arm=arm,mode=k,scale=float(scale),
                            moved=int(top[k]!=int(scores['base'][1][i])),top=top[k],**z[k]))
                    fields={}
                    for col in ['against_wording','against_original','low','bias','correct_delta']:
                        full=z['full'][col]
                        v=.5*(z['bias'][col]+full-z['centered'][col])
                        fields[col]=dict(bias=v,other=full-v,full=full)
                    effects.append(dict(j=j,seed=seed,arm=arm,changed=int(top['full']!=top['base']),
                        same_bias=int(top['full']==top['bias']!=top['base']),same_centered=int(top['full']==top['centered']!=top['base']),fields=fields))
        print(fold,len(result),flush=True)
    write(out/'values.jsonl',result);write(out/'effects.jsonl',effects);save_file(stored,out/'biases.safetensors')
    dump(out/'done.json',dict(code=digest(Path(__file__)),design=digest(root/'分解约定.md'),source=digest(src/'done.json'),
          files={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[3],root/sys.argv[2])
