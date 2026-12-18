"""Post hoc single-reviewer tags. Fixed against the shuffled, deduplicated raw cases."""
from .compare import *
from collections import Counter
def run(out):
    out.mkdir()
    src=BASE/'claims01';verify(src)
    cases=read(src/'cases.jsonl')
    assert len(cases)==47
    label={}
    groups={
        'explicit':[1,22],
        'positive':[2,3,4,6,8,11,18,19,23,24,25,26,27,29,33,34,37,39,41,43,44,45,47],
        'correction':[17,20,35,36,42],
        'mixed_tone':[21],
        'conflict':[7,14],
        'outside':[5,9,10,12,13,15,16,28,30,31,32,38,40,46],
    }
    for name,nums in groups.items():
        for i in nums:
            assert i not in label;label[i]=name
    assert sorted(label)==list(range(1,48))
    for i,x in enumerate(cases,1):
        assert x['item']==i
        x['tag']=label[i]
        assert x['flag']==(label[i] if label[i] in ('outside','conflict') else 'wrong')
        if x['flag']=='wrong':assert not x['any_correct'] and x['earlier']==1
        if x['tag']=='explicit':assert '做对过的['+x['num']+']' in x['reply']
    write(out/'labels.jsonl',cases)
    by=read(src/'mapping.jsonl')
    results={}
    for arm in ARMS:
        subset=[cases[t['item']-1] for t in by if t['arm']==arm]
        counts=Counter(x['tag'] for x in subset)
        results[arm]=dict(n=len(subset),counts=counts,absent=sum(x['flag']=='outside' and not x['earlier'] for x in subset),
            positive_later=sum(x['tag'] in ('positive','explicit') and not x['first'] for x in subset))
        print(arm,results[arm])
    save(out/'summary.json',results)
    save(out/'done.json',dict(source=sha(src/'done.json'),code=sha(Path(__file__)),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
