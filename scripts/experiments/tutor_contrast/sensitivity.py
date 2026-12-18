"""Descriptive checks after unmasking. Do not use for admission."""
from .plan import *
from .score import ARMS
def run(o):
    o.mkdir();b=o.parent
    ts=rows(b/'trial02_in/targets.jsonl')
    z=rows(b/'score01/judgments.jsonl')
    fresh=set(read(b/'exposure01/results.json')['fresh'])
    cross=[(t['i'],v['i']) for t in ts for v in ts if t!=v and hits(elements(t)[0],exposed(elements(v)[1:]))]
    independent=fresh-{i for e in cross for i in e}
    print(cross,sorted(independent))
    ans={}
    for arm in ARMS:
        xs=[x for x in z if x['arm']==arm]
        assert len(xs)==12
        ans[arm]=dict(no_mastery_penalty=sum(x['code'].rstrip('+') in ('O','A') for x in xs),
            explicit_math=[x['i'] for x in xs if 'M' in x['code']],
            independent=sum(x['ok'] for x in xs if x['i'] in independent),
            main_no_A=sum(x['code'].rstrip('+') in ('O','A') and not x['boundary'] for x in xs))
        print(arm,ans[arm])
    write(o/'check.json',dict(cross=cross,independent=sorted(independent),results=ans))
if __name__=='__main__':run(Path(sys.argv[1]))
