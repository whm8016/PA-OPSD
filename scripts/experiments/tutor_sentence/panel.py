from ..tutor_relation.source import PRE,START,TOK,Tokenizer,Path,read,write,digest,rows,add,elements,exposed,hits,facts,q,date,sys,json
ROOT=PRE.parent/'tutor_relation_20261217_r1'
def prepare(o):
    o.mkdir()
    root=ROOT/'panel01'
    proof=read(root/'receipt.json')
    skip={x['i'] for r in [1,2,3] for x in read(PRE/f'fit01/result/live{r}_examples.json')}
    seen=exposed([])
    ids=set()
    data=rows(PRE/'panel01/train.jsonl')
    for arm,n in [('fit',12),('reserve',10)]:
        path=root/(arm+'.jsonl')
        assert digest(path)==proof['files'][path.name]
        ts=rows(path)
        assert len(ts)==n and (arm=='fit' or len({facts(x)[0] for x in ts})==n)
        for t in ts:
            assert t==data[t['i']-1] and t['i'] not in skip
            sid=t['id'].split('||')[0]
            assert sid not in ids
            ids.add(sid)
            assert all(not hits(e,seen) for e in elements(t))
            assert all(date(e)<date(elements(t)[0]) for e in elements(t)[1:])
            add(o/path.name,t)
        seen=exposed([e for t in ts for e in elements(t)])
    assert digest(START)==proof['parent']
    write(o.parent/'binding.json',dict(parent=digest(START),files={f.name:digest(f) for f in o.iterdir()},seed=1217,plan=digest(o.parent/'预注册.md')))
if __name__=='__main__':prepare(Path(sys.argv[1]))
