"""Post-hoc equal-length check and overlap with sampled long generations."""
from .factor import LABEL, POLICY, SIDES, BASE, read,load,verify,sha,write,save,sys,Path,describe,CUE
from collections import Counter
import numpy as np

def run(out):
    p=BASE/'factor_panel01'
    s=BASE/'factor_stats01'
    src=BASE/'factor01/result'
    m=load(p/'manifest.json')
    assert verify(s)['source']==sha(src/'done.json') and verify(src)['inputs']==sha(p/'manifest.json')
    assert m['files']['data.jsonl']==sha(p/'data.jsonl')
    rows=read(s/'paired.jsonl')
    dev=read(BASE/'panel01/dev.jsonl')
    assert verify(BASE/'labels01')['api']==0
    human={x['number']:x for x in read(BASE/'labels01/rows.jsonl') if x['arm']=='paired'}
    audit=BASE/'audit_full01'
    assert load(audit/'verified.json')['hashes']['matched.jsonl']==sha(audit/'matched.jsonl')
    blank={x['number']:x['paired']['blank'] for x in read(audit/'matched.jsonl')}
    assert blank.keys()==human.keys()
    f=BASE/'full03/result'
    assert verify(f)['updates']==0 and sha(f/'done.json')==load(audit/'verified.json')['done']
    pairs=read(f/'paired_sample.jsonl')[1::2]
    sample={x['id']:x for x in pairs}
    assert len(sample)==32
    original=read(src/'formal.jsonl')
    assert len(original)==408
    results=[]
    for j,x in enumerate(rows):
        start=j*4;ix=x['number']-1
        k=m['indices'][start:start+4]
        assert {z[0] for z in k}=={ix} and x['q']==dev[ix]['q']
        order=[z[1] for z in k]
        assert sorted(order)==sorted(SIDES) and start//8==(start+3)//8
        y=dict(zip(order,original[start:start+4]))
        assert all(z['id']==dev[ix]['id'] for z in y.values())
        lengths={a:len(z['prompt']) for a,z in y.items()}
        n=lengths['RP']
        assert lengths=={'RR':n-1,'RP':n,'PR':n,'PP':n+1}
        cue={a:int(bool(CUE.search(z['content']))) for a,z in y.items()}
        assert all(cue[a]==x[a]['cue'] and x[a]['text']==z['content'] for a,z in y.items())
        t=dict(number=ix+1,q=x['q'],group=x['group'],length=n,first=order[0],
               rp=cue['RP'],pr=cue['PR'],diff=cue['PR']-cue['RP'])
        if ix+1 in blank:
            c='RR' if x['group']==LABEL['R'] else 'PP'
            z=sample[dev[ix]['id']]
            assert z['prompt']==y[c]['prompt'] and z['content']==blank[ix+1]['text']
            t.update(same=z['tokens'][:16]==y[c]['tokens'],observed=cue[c],
                     history=human[ix+1]['code'][0],full_cue=int(blank[ix+1]['cue']))
        results.append(t)
    assert len(results)==102
    v=np.array([t['diff'] for t in results])
    q=[t['q'] for t in results]
    z=[t for t in results if 'history' in t]
    stats=dict(pr=sum(t['pr'] for t in results),rp=sum(t['rp'] for t in results),
        effect=describe(v.tolist(),q),equal=float(np.mean([v[np.array(q)==a].mean() for a in sorted(set(q))])),
        rotations={a:dict(n=sum(t['first']==a for t in results),delta=sum(t['diff'] for t in results if t['first']==a)) for a in SIDES},
        overlap=len(z),same=sum(t['same'] for t in z),flags=Counter(str(t['observed'])+t['history'] for t in z))
    out.mkdir()
    write(out/'paired.jsonl',results);save(out/'results.json',stats)
    save(out/'done.json',dict(api=0,source=sha(s/'done.json'),labels=sha(BASE/'labels01/done.json'),
        code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(stats)
if __name__=='__main__':run(BASE/sys.argv[1])
