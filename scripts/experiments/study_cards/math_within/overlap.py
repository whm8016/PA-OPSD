"""Remove prior texts from known math reviews. This does not create a new split."""
from .score import *
def run(out):
    data=BASE/'score01'
    assert verify(data)['source']==sha(BASE/'labels01/done.json')
    old=BASE.parent/'plan_bridge_20261216_r1'
    mc=BASE.parent/'math_content_20261216_r1/blind01'
    sources={};seen=defaultdict(list);qs=set()
    for f in sorted([mc/'read.jsonl',*old.glob('review*/read.jsonl')]):
        labels=f.parent/('locked.jsonl' if f.parent!=mc else 'labels.jsonl')
        table={t['code']:t for t in read(labels)}
        sources[f.parent.name]=[sha(f),sha(labels)]
        for row in read(f):
            z=table[row['code']]
            q=str(row.get('qid',row.get('q')))
            qs.add(q)
            seen[key(row['text'])].append(dict(archive=f.parent.name,q=q,old=z.get('label',z.get('flag'))))
    rows=read(data/'rows.jsonl')
    audit=[dict(label=x['label'],q=x['q'],code=x['code'],previous=seen.get(x['digest'],[])) for x in rows]
    different=[x for x in rows if x['digest'] not in seen]
    fresh=pairs(different)
    group={x['q'] for x in audit if x['previous']}
    clean=pairs([x for x in rows if x['q'] not in group])
    t=dict(n=len(rows),common=len(rows)-len(different),common_questions=len(qs&{x['q'] for x in audit}),
        question_with_match=len(group),remaining=summarize(fresh),drop_group=summarize(clean),
        pending=[x['q'] for x in fresh],strict=[x['q'] for x in clean])
    out.mkdir()
    save(out/'results.json',t)
    write(out/'labels.jsonl',audit)
    save(out/'done.json',dict(sources=sources,api=0,source=sha(data/'done.json'),code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(t['common'],t['common_questions'],t['question_with_match'])
    for k in ['remaining','drop_group']:
        v=t[k];print(k,v['n'],v['win'],v['loss'],np.array(v['avg'])[:,4],np.array(v['ci'])[:,4])
if __name__=='__main__':run(BASE/sys.argv[1])
