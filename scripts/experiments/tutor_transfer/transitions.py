"""Count shared repairs, regressions and persistent issues on exactly the same pupils."""
from .score import *
def run(out,stage):
    out.mkdir()
    root=out.parent
    data=rows(root/stage/'per_item.jsonl')
    groups=defaultdict(dict)
    for x in data:
        if x['panel']=='dev':groups[x['i']][x['arm']]=x
    assert len(groups)==62 and all(set(g)==set(ARMS) for g in groups.values())
    results={}
    for metric in ['joint','math','A','M']:
        fixes={};losses={}
        for arm in ARMS[1:]:
            def success(t):return (not t[metric]) if metric in ('A','M') else t[metric]
            fixes[arm]={i for i,g in groups.items() if success(g[arm]) and not success(g['parent'])}
            losses[arm]={i for i,g in groups.items() if not success(g[arm]) and success(g['parent'])}
        convert=lambda d:{k:sorted(v) for k,v in d.items()}
        v=dict(common=sorted(set.intersection(*fixes.values())),unique_live=sorted(fixes['live']-set.union(*(fixes[k] for k in ARMS[2:]))),
               common_loss=sorted(set.intersection(*losses.values())),repairs=convert(fixes),losses=convert(losses))
        results[metric]=v
        print(metric,v['common'],v['unique_live'],v['common_loss'])
    write(out/'summary.json',results)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
