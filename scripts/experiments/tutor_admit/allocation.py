"""Post hoc checks on the strength of the intervention, with no model selection."""
from .plan import *
from collections import Counter
def compare(o):
    b=o.parent
    lin=read(b/'lineage01/report.json')
    assert lin['sha']==digest(b/'lineage01/examples.jsonl')
    cases=rows(b/'lineage01/examples.jsonl')
    o.mkdir()
    modes=['history','hint','all']
    trend=[]
    for r in range(1,4):
        arms=read(b/('cycle%02d_in'%r)/'manifest.json')['arms']
        w={k:{x['i']:x['mass'] for batch in v['batches'] for x in batch} for k,v in arms.items()}
        if r==1:w['fixed']=w['live']
        assert all(len(v)==24 for v in w.values())
        if r==1:fixed=w['fixed']
        assert fixed==w['fixed']
        gap={}
        for k in ('fixed','once','perm'):
            dif=[v-w[k][i] for i,v in w['live'].items()]
            gap[k]=dict(changed=sum(abs(x)>1e-7 for x in dif),shift=sum(dif)/24,redistributed=sum(map(abs,dif))/24)
        metrics={}
        for mode in modes:
            unit=[]
            for c in cases:
                hit=c['rounds'][r-1]
                if hit['mode']!=mode:continue
                x=hit['feedback'][0]
                assert x['name'].endswith('_F')
                if r<3:
                    y=c['rounds'][r]['feedback'][0]
                    unit.append('unknown' if x['unclear'] or y['unclear'] else ('kept' if x['ok'] else 'repaired') if y['ok'] else ('lost' if x['ok'] else 'still_bad'))
                else:unit.append('not_observed')
            metrics[mode]=dict(Counter(unit))
        tr=dict(round=r,history_mass={k:sum(v.values())/24 for k,v in w.items()},vs=gap,following_F=metrics)
        trend.append(tr)
        print(tr)
    apps={k:rows(b/'cycle03/result'/(k+'_dev.jsonl')) for k in w}
    identical={}
    for k,v in apps.items():
        pairs=list(zip(apps['live'],v,strict=True))
        assert len(pairs)==140 and all(a['id']==c['id'] and a['prompt']==c['prompt'] for a,c in pairs)
        identical[k]=sum(a['content']==c['content'] for a,c in pairs)
    print(identical)
    write(o/'data.json',dict(trend=trend,same_text=identical))
if __name__=='__main__':compare(Path(sys.argv[1]))
