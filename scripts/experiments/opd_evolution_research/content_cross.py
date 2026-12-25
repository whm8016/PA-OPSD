"""Post hoc cross-tabulations of paid Content against prior local flags, no inference or new calls."""
from .common import *
from collections import Counter,defaultdict
from .budget_read import ORDER
def analyze(a,b):
    assert a['id']==b['id'] and a['index']==b['index'] and a['input_hash']==b['input_hash']
    good=a['scores'] is not None and b['scores'] is not None
    def diff(k):
        if good:return a['scores'][k]-b['scores'][k]
    return dict(idx=a['index'],q=a['q'],stratum=a['stratum'],same=a['request']==b['request'],ok=good,
         math=(a['finished']-b['finished'] if a['stratum']!='image' else None),
         assertion=a['unsupported']-b['unsupported'],history=a['history']-b['history'],
         past=a['mistake']-b['mistake'],size=a['size']-b['size'],
         overall=diff('overall_score'),history_score=diff('history_score'))
def details(rows0,k):
    v=[s for s in rows0 if s['ok']]
    scores=[x[k] for x in v]
    return dict(total=len(rows0),n=len(v),gain=sum(x>0 for x in scores),tie=scores.count(0),
           loss=sum(x<0 for x in scores),points=sum(scores),nq=len({x['q'] for x in v}),
           d_length=sum(t['size'] for t in v),unchanged=sum(t['same'] for t in v))
def run(out,official,past):
    a=read(use(official,'verified.json'))
    assert a['observations']==168 and a['usage']['retries']==0
    px=read(use(past,'report.json'))['meta']['claims']
    flags={(v['variant'],v['idx']):v for v in rows(use(past,'samples.jsonl'))}
    local={(v['variant'],v['idx']):v for v in rows(use(px,'samples.jsonl'))}
    score=rows(use(official,'samples.jsonl'))
    groups=defaultdict(dict);flat=[];req=defaultdict(list)
    for x in score:
        m=x['model'];k=(m,x['index']);t=flags[k];l=local[k]
        assert t['id']==x['id']==l['id'] and x['input_hash']==l['input_hash'] and x['body']==l['contents']
        assert all(t[h]==x[h] for h in ('finished','quote','history'))
        assert x['unsupported']==int(bool(t['quote']))
        z=dict(**x,mistake=t['mistake'],pastwhy=t['why'],pasttag=t['tag'],size=l['size'])
        assert x['index'] not in groups[m];groups[m][x['index']]=z;flat.append(z)
        req[x['request']].append(z)
    assert len(groups)==6 and len(flat)==168 and len(req)==157
    # Equal requests can occur under different conditions or people, so only identical person-and-request labels are merged.
    once={}
    for t in flat:
        r=once.setdefault((t['index'],t['request']),t)
        assert all(r[k]==t[k] for k in ['body','id','finished','quote','history','scores','pasttag','size'])
    cols={}
    for tag,items in [('observations',flat),('one_per_person_request',list(once.values()))]:
        counts={}
        for name,subset in [('all',items),('cited',[x for x in items if x['history']]),
          ('uncited',[x for x in items if not x['history']]),('assertion',[x for x in items if x['unsupported']]),
          ('cited_and_no_flag',[x for x in items if x['history'] and not x['unsupported']]),
          ('past_error',[x for x in items if x['mistake']])]:
            ok=[x for x in subset if x['scores']]
            counts[name]=dict(n=len(subset),scored=len(ok),people=len({x['index'] for x in ok}),questions=len({x['q'] for x in ok}),
                 history=dict(Counter(x['scores']['history_score'] for x in ok)),
                 overall=dict(Counter(x['scores']['overall_score'] for x in ok)),
                 sum_history=sum(x['scores']['history_score'] for x in ok),sum_overall=sum(x['scores']['overall_score'] for x in ok))
        cols[tag]=counts
    pairs=[];sizes={}
    for contrast in ORDER:
        m,n=(f+'_42@J' for f in contrast.split('-'))
        vv=[analyze(t,groups[n][i]) for i,t in groups[m].items()]
        assert len(vv)==28
        pairs.extend(dict(pair=contrast,**v) for v in vv)
        sizes[contrast]={}
        d=read(use(official,'summary.json'))['deltas'][contrast]['all']
        assert all(d[k]==w for k,w in details(vv,'overall').items() if k in d)
        for k in ('math','assertion','history','past'):
            tab={}
            for dx in (-1,0,1,None):
                vv0=[t for t in vv if t[k]==dx]
                if vv0:tab[str(dx)]={y:details(vv0,y) for y in ('overall','history_score')}
            assert sum(u['overall']['total'] for u in tab.values())==28
            sizes[contrast][k]=tab
    lines(out/'samples.jsonl',flat);lines(out/'changes.jsonl',pairs)
    write(out/'report.json',dict(official=official,past=past,counts=cols,tables=sizes,api=0,updates=0))
    print('distinct',len(once),'records',len(flat),'comparisons',len(pairs))
