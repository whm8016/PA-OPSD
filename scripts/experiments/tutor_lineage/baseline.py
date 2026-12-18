from .evaluate import *
def run(out):
    out.mkdir();o=out.parent
    dev=rows(o/'panel01/dev.jsonl')
    pairs=rows(o/'panel01/dev_pairs.jsonl')
    f=receipt(o/'capture01',False)
    tok=tokenizer()
    g=rows(f/'parent_dev.jsonl')
    r=[trace(x,y,tok) for x,y in zip(dev,g,strict=True)]
    a=evaluate_pairs(pairs,r)
    d=dict(**summary(r),pairs=aggregate(a))
    diagnosis(out,dev)
    write(out/'claims.json',r)
    write(out/'pairs.json',a)
    write(out/'summary.json',d)
    print(d)
    for k in ('train','dev'):
        items=rows(o/('panel01/'+k+'.jsonl'))
        paired=rows(o/('panel01/'+k+'_pairs.jsonl'))
        pos=Counter()
        for t in paired:
            indices=[next(i for i,w in enumerate(split(items[t[side]-1])[1][H]) if q(w)==t['h']) for side in ('yes','no')]
            pos[str(indices)]+=1
        write(out/(k+'_positions.json'),pos)
if __name__=='__main__':run(Path(sys.argv[1]))
