"""Keep all outputs, compare decisions per person, report separate panels."""
from .plan import *
from ..tutor_separate.score import grade,exact
from collections import Counter
import hashlib
ARMS=['base','ce','pool','static','live','once','refresh']
def tab(xs,arms):
    out={};by={(x['i'],x['arm']):x for x in xs}
    assert len(xs)==len(by)
    ids=sorted(set(x['i'] for x in xs))
    for arm in arms:
        a=[by[i,arm] for i in ids]
        pair={}
        for m in ['ok','math','history','assume','use']:
            plus=[x['i'] for x in a if by[x['i'],'refresh'][m] and not x[m]]
            minus=[x['i'] for x in a if not by[x['i'],'refresh'][m] and x[m]]
            pair[m]=dict(plus=plus,minus=minus,p=exact(len(plus),len(minus)))
        out[arm]=dict(n=len(a),**{k:sum(x[k] for x in a) for k in [*grade('O'),'template','empty','limit']},
            same=sum(x['text']==by[x['i'],'refresh']['text'] for x in a),
            loose=sum(x['ok'] or x['code']=='A' for x in a),pairs=pair)
    return out
def gate(t):
    return all(t['refresh']['ok']>t[k]['ok'] for k in ('static','pool')) and all(t['refresh']['math']<=t[k]['math'] and t['refresh']['use']>=t[k]['use'] for k in ('base','static'))
def run(o):
    b=o.parent;o.mkdir();d=b/'blind01'
    rec=read(d/'receipt.json')
    for k,h in rec['hashes'].items():assert digest(d/k)==h
    assert rec['raw']==digest(b/'audit_fit01/raw.jsonl')
    marks=read(b/'marks.json');old=read(d/'reuse.json')
    assert set(marks)=={str(x['j']) for x in rows(d/'pending.jsonl')} and not set(marks)&set(old)
    marks.update(old)
    blind={str(x['j']):x for x in rows(d/'blind.jsonl')}
    assert set(marks)==set(blind)
    data=[]
    for x,raw in zip(rows(d/'links.jsonl'),rows(b/'audit_fit01/raw.jsonl'),strict=True):
        j=str(x['j']);z=blind[j];code,reason=marks[j]
        assert all(z[k]==x[k] for k in ('key','typ','i')) and reason.strip()
        assert z['text']==raw['text'] and all(x[k]==v for k,v in raw.items() if k!='text')
        assert z['key']==hashlib.sha256((z['typ']+'|'+str(z['i'])+'|'+z['text']).encode()).hexdigest()
        item=dict(x,text=z['text'],code=code,reason=reason,reused=j in old,**grade(code))
        add(o/'items.jsonl',item);data.append(item)
    assert len(data)==len({(v['typ'],v['i'],v['arm']) for v in data})==289
    groups={k:[t for t in data if t['typ']==k] for k in ['dev','extra','train']}
    groups['no6']=[t for t in groups['extra'] if t['i']!=6]
    groups['new_history']=[t for t in groups['extra'] if t['i'] not in [6,43,74]]
    groups['combined']=groups['dev']+groups['extra']
    groups['no_prior']=[t for t in groups['combined'] if t['i'] not in read(b/'diagnosis01/report.json')['prior_history_overlap']+[46]]
    panels={k:tab(v,ARMS if k!='train' else ['once','refresh']) for k,v in groups.items()}
    for k,v in panels.items():
        print(k,v['refresh']['n'],[(a,r['ok'],r['math'],r['use'],r['assume'],r['history']) for a,r in v.items()])
        if 'static' in v:print('vs static',v['static']['pairs']['ok'])
    ok=gate(panels['dev']) and gate(panels['extra'])
    assert [panels[k]['refresh']['n'] for k in ('dev','extra','train','no6','new_history','combined')]==[24,15,8,14,12,39]
    print('gate',ok)
    write(o/'results.json',dict(panels=panels,gate=ok,hashes=[digest(b/'marks.json'),digest(o/'items.jsonl')],counts=dict(pending=len(marks)-len(old),reuse=len(old),raw=len(data))))
if __name__=='__main__':run(Path(sys.argv[1]))
