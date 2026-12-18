"""Check whether improvements persisted and whether targets appear with delay."""
from .paths import *
def run(o):
    o.mkdir()
    b=o.parent
    by={(r['arm'],r['i']):r for r in rows(b/'paths01/labeled.jsonl')}
    people=rows(b/'source01/people.jsonl')
    persist=[];ever=[];mistakes=[]
    for t in people:
        i=t['i']
        states=[status(by[a,i]) for a in HIST+TEST]
        if all(s=='bad' for s in states):persist.append(i)
        if states[0]=='bad' and 'ok' in states[1:4]:
            ever.append(i)
            first=states.index('ok')
            if 'bad' in states[first+1:4]:mistakes.append(i)
        add(o/'series.jsonl',dict(i=i,states=states))
    targets=[]
    for k,g in enumerate(read(b/'probe01_in/lessons.json')):
        for x in g:
            i=x['i'];want=x['prefix']+x['step']
            arms=[a for a in HIST+TEST if by[a,i]['tokens'][:len(want)]==want]
            if arms:targets.append([i,k//2+1,arms])
    result=dict(always_bad=persist,ever_recovered=ever,reverted=mistakes,exact=targets,entry=digest(__file__))
    print(result)
    write(o/'summary.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
