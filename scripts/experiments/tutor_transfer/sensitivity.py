"""Additional exposure and single-question sensitivity analyses. No model selection."""
from .score import *
def run(out,score,verify):
    out.mkdir()
    root=out.parent
    exams=rows(root/score/'per_item.jsonl')
    checked=read(root/verify/'summary.json')
    groups={}
    for name,cond in [
        ('previous_and_early_excluded',lambda t:t['panel']=='train' and t['i'] in checked['less_exposed']),
        ('no_history_overlap',lambda t:t['panel']=='dev' and t['i'] in checked['all_roles_clean']),
        ('extra_no_history_overlap',lambda t:'extra' in t['sets'] and t['i'] in checked['all_roles_clean']),
        ('all_transfer',lambda t:t['panel']=='dev'),
        ('seen_question_this_run',lambda t:t['panel']=='train' and t['q'] in trained(root)),
        ('never_trained_this_run',lambda t:t['panel']=='train' and t['q'] not in trained(root))]:
        pop=defaultdict(dict)
        for t in exams:
            if cond(t):pop[t['i']][t['arm']]=t
        assert all(set(v)==set(ARMS) for v in pop.values())
        totals={arm:sum(x[arm]['joint'] for x in pop.values()) for arm in ARMS}
        detail={};pair={}
        for arm in ARMS:
            detail[arm]=dict(math=sum(x[arm]['math'] for x in pop.values()),by_topic=Counter(x[arm]['q'] for x in pop.values() if x[arm]['joint']))
            if arm=='live':continue
            r=contrast(pop,'live',arm)
            loo=[r['delta']-v for v in r['qdelta'].values()]
            r['without_one_topic']=[min(loo),max(loo)] if loo else []
            pair[arm]=r
        groups[name]=dict(n=len(pop),totals=totals,details=detail,comparison=pair,ids=sorted(pop))
        print(name,len(pop),totals)
    write(out/'summary.json',groups)
def trained(root):
    return {x['current'] for k in (1,2,3) for x in sum(read(root/f'phase0{k}_in/live.json'),[])}
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
