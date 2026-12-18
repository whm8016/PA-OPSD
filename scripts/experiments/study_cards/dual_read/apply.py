"""Commit the calibrated selections first, then open the pre-existing judgment receipts."""
from .calibrate import *
from .evaluate import validate,primary,interval,PAIRS

def inputs_lock():
    return {str(p):sha(p) for p in [BASE/'fit01/done.json',BASE/'freeze01/done.json',Path(__file__),
            Path(__file__).with_name('evaluate.py')]}
def run(out):
    out.mkdir()
    lock=inputs_lock()
    assert verify(BASE/'fit01')['files']==files()
    model=load(BASE/'fit01/results.json')
    weights={k:np.array(t['model']['weight']) for k,t in model.items()}
    data=validate(BASE/'freeze01')
    output=[]
    for r,(src,texts) in zip(data,inputs(),strict=True):
        methods={}
        for k,w in weights.items():
            if r['image']:methods[k]=dict(choice=0,score=[],pairs={})
            else:
                x=np.column_stack([r['math'],r['ped'],[math.log1p(len(t)) for t in texts]])
                val=x@w
                allowed=r['multi'][0]['allowed']
                idx=top(val,allowed,r['h'],0)
                assert r['flags'][idx]['refs']==r['flags'][0]['refs']
                pairs={m:int(val[j]>val[i])-int(val[j]<val[i]) for m,(i,j) in PAIRS.items()}
                methods[k]=dict(choice=idx,score=val.tolist(),pairs=pairs)
        output.append(dict(id=r['id'],qid=r['qid'],j=r['j'],h=r['h'],methods=methods))
    assert inputs_lock()==lock
    write(out/'choices.jsonl',output)
    save(out/'done.json',dict(files=lock,api=0,hashes={'choices.jsonl':sha(out/'choices.jsonl')}))
    print({k:sum(r['methods'][k]['choice']!=0 for r in output) for k in weights})
def score(out):
    out.mkdir()
    flip=BASE/'apply01'
    assert verify(flip)['files']==inputs_lock()
    receipt=BASE/'score01'
    assert verify(receipt)['frozen']==sha(BASE/'freeze01/done.json')
    rows=read(receipt/'paired.jsonl')
    new=read(flip/'choices.jsonl')
    marks=read(receipt/'math.jsonl')
    assert len(new)==len(rows)==140
    for v,z in zip(rows,new,strict=True):
        assert z['id']==v['id'] and z['qid']==v['qid']
        for k,m in z['methods'].items():
            v['source']['cal_'+k]=NAMES[m['choice']]
    results={}
    for k in COLS:
        rep=primary(rows,'cal_'+k)
        math_results={}
        for mode in ['old','hint','blank','new']:
            cases=[r for r in marks if (r['mode']==mode or mode=='new' and r['mode']!='old') and r['p_e']]
            vals=[]
            for r in cases:
                y=new[r['j']]['methods'][k]['pairs'][r['mode']]
                vals.append(.5 if y==0 else int(r['tags'][int(y>0)]=='P'))
            math_results[mode]=dict(n=len(vals),hits=sum(vals),ci=interval(cases,vals))
        results[k]=dict(content=rep,math=math_results)
        print(k,rep['changed'],rep['both']['bounds'][0][4],math_results['new']['hits'])
    save(out/'results.json',results)
    save(out/'done.json',dict(files=inputs_lock(),flip=sha(flip/'done.json'),receipts=sha(receipt/'done.json'),
                         api=0,hashes={'results.json':sha(out/'results.json')}))
if __name__=='__main__':
    assert __debug__
    {'freeze':run,'score':score}[sys.argv[1]](BASE/sys.argv[2])
