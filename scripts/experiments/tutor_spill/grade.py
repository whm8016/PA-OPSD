"""Keep panel.py and its original anonymous lock unchanged. Disambiguate citation and math flags."""
from .panel import ROOT,load,digest,dump,rows,write,mp,je,Path,sys
def evaluate(out,src,labels):
    out.mkdir()
    for f,v in load(src/'lock.json').items():assert digest(Path(f))==v
    assert load(src/'summary.json')['n']==140
    blind={z['idx']:z for z in rows(src/'blind.jsonl')}
    tagged=mp.parse(labels,blind)
    report={};metrics={};allrows=[]
    for k in ['cal','scale']:
        group=[]
        for z in rows(src/'members.jsonl'):
            if z['arm']!=k or z['idx'] not in blind:continue
            t,s=tagged[z['idx']]
            z['unknown_id']=z.pop('unknown')
            group.append(dict(**z,tag=t,reason=s,error=int(t[0]=='E'),unknown=int(t[0]=='U'),upper=int(t[0]!='P'),direct=int('D' in t),useful=int(t=='P')))
        assert len(group)==86
        allrows+=group
        report[k]=group
        metrics[k]={m:sum(z[m] for z in group) for m in ('error','unknown','upper','direct','useful','repeat','cap','empty','unfinished','length')}
    a,b=report.values()
    assert [(z['j'],z['q']) for z in a]==[(z['j'],z['q']) for z in b]
    results={m:je.paired([x['q'] for x in a],[x[m]-y[m] for x,y in zip(a,b)]) for m in metrics['cal']}
    write(out/'records.jsonl',allrows)
    dump(out/'results.json',dict(groups=metrics,paired=results,lock=digest(src/'lock.json'),labels=digest(labels),entry=digest(Path(__file__))))
    print(metrics,results['error'],results['useful'])
if __name__=='__main__':evaluate(ROOT/sys.argv[1],ROOT/sys.argv[2],ROOT/sys.argv[3])
