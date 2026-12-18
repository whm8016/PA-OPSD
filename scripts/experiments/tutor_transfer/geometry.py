"""Compare effective LoRA matrices without materializing the full backbone."""
from .lessons import PRE,read,write,digest,Path,sys
from safetensors import safe_open
import numpy as np
from contextlib import ExitStack
def run(out,partial=False):
    out.mkdir()
    root=out.parent
    runs={'parent':(PRE/'weights01','live3'),'one':(root/'weights02','live'),
          'two':(root/'weights03','live'),'live':(root/'weights04','live')}
    if not partial:runs.update({a:(root/'weights05',a) for a in ['frozen','once','replay']})
    gram=np.zeros((len(runs),len(runs)))
    names=list(runs)
    with ExitStack() as st:
        files=[]
        for stage,(where,tag) in runs.items():
            f=where/tag/'adapter_model.safetensors'
            meta=read(where/tag/'adapter_config.json')
            assert meta['r']==8 and meta['lora_alpha']==16 and not meta.get('use_rslora')
            assert digest(f)==read(where/(tag+'_receipt.json'))['sha']
            files.append(st.enter_context(safe_open(f,framework='np')))
        assert all(v.keys()==files[0].keys() for v in files)
        assert len(files[0].keys())==392
        for key in files[0].keys():
            if 'lora_A' not in key:continue
            aa=np.vstack([v.get_tensor(key).astype('float64') for v in files])
            bb=np.hstack([v.get_tensor(key.replace('lora_A','lora_B')).astype('float64') for v in files])
            # <2 B_i A_i, 2 B_j A_j>_F  summed over the two rank dimensions.
            gram+=4*((aa@aa.T)*(bb.T@bb)).reshape(len(names),8,len(names),8).sum(axis=(1,3))
    delta=gram-gram[:1,:]-gram[:,:1]+gram[0,0]
    norm=np.sqrt(delta.diagonal().clip(min=0))
    pairs={}
    for i,t in enumerate(names[1:],1):
        receipt=read(runs[t][0]/(runs[t][1]+'_receipt.json'))
        assert abs(norm[i]-receipt['effective'])<2e-5
        for j,s in enumerate(names[1:i],1):
            pairs[t+'_'+s]=dict(cos=float(delta[i,j]/norm[i]/norm[j]),dist=float(np.sqrt(delta[i,i]+delta[j,j]-2*delta[i,j])))
    result=dict(norm=dict(zip(names,norm.tolist())),pairs=pairs)
    write(out/'geometry.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]),'--partial' in sys.argv)
