"""Offline causal bookkeeping for the selection rule, not a model of teaching quality."""
from .evaluate import *
def run(out):
    out.mkdir()
    o=out.parent
    f=receipt(o/'fit01')
    c=receipt(o/'capture01',False)
    items=rows(o/'panel01/train.jsonl')
    pool=rows(o/'panel01/train_pairs.jsonl')
    ids={t[z] for t in pool for z in ('yes','no')}
    a=[t for t in items if t['i'] in ids]
    parent=rows(c/'parent_train.jsonl')
    selected={}
    for arm in ['live','plain','frozen']:
        rr=[]
        for k in range(3):
            src=parent if k==0 or arm=='frozen' else rows(f/(arm+str(k)+'_train.jsonl'))
            ref=select(a,pool,parent,k)
            actual=select(a,pool,src,k)
            silence=[dict(u,content='') for u in src]
            random_only=select(a,pool,silence,k)
            def idset(rows):return {(r['current'],r['h'],r['yes'],r['no']) for r in rows}
            r=[claim(t,g['content']) for t,g in zip(a,src,strict=True)]
            assert actual==read(f/(arm+str(k+1)+'_pairs.json'))
            g=[v for v in rows(f/'steps.jsonl') if v['tag']==arm+str(k+1)]
            term=sum(v['loss']-v['ce'] for v in g)
            rr.append(dict(arm=arm,round=k+1,wrong=sum(t['risk']==5 for t in r),
                unknown=sum(t['risk']==1 for t in r),outside_or_ambiguous=sum(t['risk']==3 for t in r),
                ok=sum(t['ok'] for t in r),nonzero_selected=sum(t['score']>0 for t in actual),
                same_frozen=len(idset(actual)&idset(ref)),same_random=len(idset(actual)&idset(random_only)),
                steps=len(g),avg_penalty=term/len(g),fraction_loss=term/sum(v['loss'] for v in g),
                pair_gap_min=min(min(v['paired']) for v in g)))
        selected[arm]=rr
        for x in rr:print(x)
    write(out/'signals.json',selected)
    groups=rows(o/'panel01/dev_pairs.jsonl')
    rowsout={}
    for m in MODELS:
        readouts=read(o/('eval01/'+m+'_pairs.json'))
        rowsout[m]=[t['strict'] for t in readouts]
    write(out/'strict.json',rowsout)
    for arm in ['live','frozen','once']:
        d=o/(arm+'01')
        if (d/'hashes.json').is_file():
            assert all(digest(f/k)==v for k,v in read(d/'hashes.json').items())
    write(out/'interim.json',dict(all_checked=True))
if __name__=='__main__':run(Path(sys.argv[1]))
