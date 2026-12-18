from .train import *
from .moves import inner,delta,stats,safe_open,np,ExitStack
from collections import Counter
def diagnose(o,stage):
    b=o.parent;d=b/stage/'result'
    assert read(b/('audit_'+stage)/'passed.json')['passed']
    assert digest(d/'trace.jsonl')==read(d/'done.json')['sha']['trace.jsonl']
    tr=rows(d/'trace.jsonl');steps=rows(d/'steps.jsonl')
    arms=['full','fixed','live'];o.mkdir();result={}
    for k in arms:
        xs=[x for x in tr if x['tag']==k]
        norms=[x['norm'] for x in steps if x['tag']==k]
        assert len(xs)==16 and len(norms)==8
        for x in xs:
            y=x['mass'];l=len(y)
            add(o/'per_person.jsonl',dict(name=k,i=x['i'],size=l,roll_ends=x['roll'][-1]==151645,transferred=sum(y),
                potential=sum(x['tv']),last10=sum(y[-10:]),peak=int(np.argmax(y)),max=max(y)))
        per=[v for v in rows(o/'per_person.jsonl') if v['name']==k]
        tot=sum(v['transferred'] for v in per)
        out=dict(clip_count=sum(x>1 for x in norms),mean_norm=float(np.mean(norms)),
            limit=sum(v['size']==160 for v in per),total=tot,retained=tot/sum(v['potential'] for v in per),
            tail=sum(v['last10'] for v in per)/tot,tail_peak=sum(v['size']-v['peak']<=10 for v in per),
            changed=sum(v['copy']!=v['roll'] for v in xs))
        if k=='full':out['note']='The transfer statistics are counterfactual in this arm. The actual target equals the revised distribution.'
        result[k]=out;print(k,out)
    with ExitStack() as stack:
        models={}
        for k in ['parent']+arms:
            path=START if k=='parent' else d/k/'adapter_model.safetensors'
            if k!='parent':assert digest(path)==read(d/(k+'_receipt.json'))['sha']
            models[k]=stack.enter_context(safe_open(str(path),framework='np'))
        sums={(a,g):np.zeros(3) for a,g in [('live','fixed'),('live','full'),('fixed','full')]}
        for key in models['parent'].keys():
            if '.lora_A.' not in key:continue
            other=key.replace('.lora_A.','.lora_B.')
            w={k:(m.get_tensor(other).astype('float64'),m.get_tensor(key).astype('float64')) for k,m in models.items()}
            change={k:delta(*w[k],*w['parent']) for k in arms}
            for a,g in sums:
                x,y=change[a],change[g]
                sums[a,g]+=4*np.array([inner(x,x),inner(y,y),inner(x,y)])
        for (a,g),v in sums.items():
            z=stats(v)
            for k,h in [(a,'generic'),(g,'skill')]:
                assert np.isclose(z[h],read(d/(k+'_receipt.json'))['effective'],rtol=1e-6)
            result[a+'-'+g]=dict(cos=z['cos'],split=z['split'],distance=float(np.sqrt(v[0]+v[1]-2*v[2])))
            print(a,g,result[a+'-'+g])
    write(o/'effects.json',result)
if __name__=='__main__':diagnose(Path(sys.argv[1]),sys.argv[2])
