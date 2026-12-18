"""Item-only review sheets. No scores, responses, teacher answers, old equation or KC labels in blind views."""
from common import *
from collections import Counter

SEEN={'103','245','256','643','1035','1140','1142','2422','1120','2293','2384','2423','2679','3817','1482','1487','1923','327','1102','2294','3816','167','1522','152','4193'}
IMAGE=ROOT/'data/xes3g5m/official/XES3G5M/metadata/images'
def run(out,lock='lock01'):
    p=source(lock)
    src=SRC/'algebra02/samples.jsonl';bank=BASE/'routes01/items.jsonl';it=SRC/'inventory01/items.jsonl'
    for g in (src,bank,it):checkfile(g,read(p/'inputs.json')[str(g.relative_to(ROOT))])
    ids=sorted((r['q'] for r in rows(src) if not r['aux']),key=int)
    assert len(ids)==325
    static={r['q']:r for r in rows(bank)}
    train={r['q']:r for r in rows(it)}
    prior={train[i]['cluster'] for i in SEEN if i in train}
    hold={train[i]['cluster'] for i in ids if train[i]['item_fold']==2 or static[i]['image']}-prior
    assert not hold&prior
    groups={'hold':[],'development':[],'known':[]};files=[src,bank,it]
    for i in ids:
        x=static[i];c=train[i]['cluster']
        group='known' if c in prior else 'hold' if c in hold else 'development'
        refs=re.findall(r'[\w-]+image_\d+',x['stem']+' '+str(x['options']),flags=re.ASCII)
        paths=[IMAGE/(r+'.png') for r in refs]
        for a in paths:
            assert a.parent==IMAGE and not a.name.startswith(('answer','analysis'))
            if a.exists():files.append(a)
        groups[group].append(dict(q=i,cluster=c,kind=x['kind'],image=x['image'],stem=x['stem'],options=x['options'],
                                  image_id=refs,readable=[a.is_file() for a in paths]))
    assert not {r['cluster'] for r in groups['development']}&hold
    sign(out,files)
    for group,z in groups.items():lines(out/(group+'.jsonl'),z)
    st={k:dict(n=len(d),clusters=len({r['cluster'] for r in d}),strata=Counter(r['kind']+('图' if r['image'] else '文') for r in d)) for k,d in groups.items()}
    save(out/'summary.json',dict(groups=st,criterion='train item_fold 2 plus all image-bearing clusters, excluding prior seen clusters',seen=sorted(SEEN),api=0))
    print(st)
