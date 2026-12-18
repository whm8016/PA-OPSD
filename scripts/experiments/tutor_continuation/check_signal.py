from ..tutor_inheritance.panel import *
import statistics
def run(o):
    o.mkdir()
    root=o.parent.parent/'tutor_inheritance_20261216_r1'
    assert read(root/'audit_probe01/passed.json')['passed']
    tr=sum([z['rows'] for z in rows(root/'probe01/result/trace.jsonl')],[])
    examples=rows(root/'pairs01/pairs.jsonl')
    for r,x in zip(tr,examples,strict=True):
        assert r['i']==x['i'] and len(x['tail'])==len(r['raw'])==len(r['clear'])
        d=[max(a-c,0) for a,c in zip(r['clear'],r['raw'])]
        frac=d[0]/sum(d) if sum(d) else 0
        info=dict(i=r['i'],n=len(d),first_delta=d[0],share=frac,weight=.5/len(d)+.5*frac if sum(d) else 1/len(d),
              count_rest=sum(z>0 for z in d[1:]),sum_rest=sum(d[1:]),margin=r['margin'],rank=r['rank'])
        print(info)
        add(o/'signal.jsonl',info)
    print('total',sum(len(x['tail']) for x in examples),'n',len(tr))
if __name__=='__main__':run(Path(sys.argv[1]))
