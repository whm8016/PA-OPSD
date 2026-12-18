from .probe_stats import *
def run(out):
    out.mkdir()
    src=BASE/'probe_stats01'
    verify(src)
    stats={}
    for arm in ['uniform','sft420']:
        for flag in [True,False]:
            g=[x for x in read(src/(arm+'.jsonl')) if x['strict'] or not flag]
            rows=[]
            for x in g:
                def delta(a,b):return (x[a]['prob']-x[b]['prob'])*(1 if x['near'] else -1)
                a=delta('original','swap')
                b=delta('mirror','both')
                rows.append(dict(number=x['number'],q=x['q'],first=a,second=b,difference=a-b,average=(a+b)/2))
            name=arm+('_strict' if flag else '_all')
            stats[name]={key:describe([x[key] for x in rows],[x['q'] for x in rows]) for key in ('first','second','difference','average')}
            assert stats[name]['average']['mean']==load(src/'summary.json')[name]['main']['prob']['mean']
            print(name,stats[name]['difference'])
            write(out/(name+'.jsonl'),rows)
    save(out/'summary.json',stats)
    save(out/'done.json',dict(source=sha(src/'done.json'),entry=sha(Path(__file__)),hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
