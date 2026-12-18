"""Check the matched, unmodified source records and measure order sensitivity."""
from .evaluate import *

def run(out,stage):
    out.mkdir()
    o=out.parent
    f=receipt(o/stage,False)
    meta=read(f/'setup.json')
    assert meta['entry']==digest(Path(__file__).with_name('order.py')) and meta['steps']==0
    assert read(f/'done.json')['steps']==0
    paired=rows(o/'panel01/dev_pairs.jsonl')
    dev=rows(o/'panel01/dev.jsonl')
    tok=tokenizer()
    result={}
    for model in MODELS+['live1','live2']:
        if model!='parent':
            assert meta['sources'][model]==read(o/('fit01/result/'+model+'_receipt.json'))['sha']
        result[model]={}
        for view in ['native','first','last']:
            prefix=model+'_'+view
            sub=read(f/(view+'.json'))
            for j,t in enumerate(sub):
                r=paired[j//2]
                a=dev[r['yes' if j%2 else 'no']-1]
                assert t['id']==a['id'] and t['h']==r['h']
                old,oc,ot=split(a);new,nc,nt=split(t)
                h1,h2=oc.pop(H),nc.pop(H)
                assert old==new and ot==nt and oc==nc and sorted(h1)==sorted(h2)
                assert a['public'][0]==t['public'][0]
                if view=='native':assert h1==h2 and t['prompt']==a['prompt']
                else:assert q(h2[0 if view=='first' else -1])==t['h']
            gens=rows(f/(prefix+'.jsonl'))
            claims=[trace(t,g,tok,48) for t,g in zip(sub,gens,strict=True)]
            pairs=evaluate_pairs(paired,claims,True)
            gaps=rows(f/(prefix+'_gap.jsonl'))
            assert len(gaps)==len(gens)==44
            for i,row in enumerate(pairs):
                a,b=gaps[2*i:2*i+2]
                assert row['h']==a['h']==b['h'] and a['i']==row['no'] and b['i']==row['yes']
                row.update(no_gap=a['gap'],yes_gap=b['gap'],direction=int(a['gap']<b['gap']),
                         signed=int(a['gap']<0<b['gap']),top=int(a['top']==106670 and b['top']==32664))
            result[model][view]=dict(**aggregate(pairs),**{k:sum(a[k] for a in pairs) for k in ['direction','signed','top']})
            write(out/(prefix+'_pairs.json'),pairs)
            write(out/(prefix+'_reads.json'),claims)
        views=[read(out/(model+'_'+v+'_pairs.json')) for v in ('native','first','last')]
        result[model]['all_views']={k:sum(all(x[k] for x in tri) for tri in zip(*views,strict=True))
                                    for k in ['loose','strict','direction','signed','top']}
        print(model,[tuple(z[k] for k in ['strict','signed','top']) for z in list(result[model].values())])
    write(out/'results.json',result)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
