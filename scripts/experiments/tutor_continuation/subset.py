"""Sensitivity only. Do not replace the fixed denominator."""
from .score import *
def run(o):
    b=o.parent;o.mkdir()
    given=read(b/'overlap01/counts.json')['combined_dev']
    score=rows(b/'score_dev/items.jsonl')
    full={}
    for key,blocked in [('no_current',set(given['same'])),('no_visible',set(given['same']+given['other']))]:
        by=defaultdict(dict)
        for x in score:
            if x['i'] not in blocked:by[x['arm']][x['i']]=x
        result={tag:dict(summary=summary(v.values()),to_live=pair(v,by['live'])) for tag,v in by.items()}
        full[key]=result
        print(key,len(by['live']),[(tag,z['summary']['joint']) for tag,z in result.items()])
    write(o/'sensitivity.json',full)
if __name__=='__main__':run(Path(sys.argv[1]))
