"""Secondary audit of frozen judge output. Never changes the labels or scores in the primary analysis."""
from collections import Counter,defaultdict
from statistics import mean
from .v3_input import Path,sys,sha,get,many,pack,write,save,re,csvrows,RAW
from .v3_metrics import tab,ratio,confusion
from .v3_pairs import paired
import numpy as np

def excerpts(r,task):
    j=r[task]
    if not j:return []
    out=[]
    def excerpt(key,quote,note,needed):
        if not needed and not quote.strip():return
        out.append(dict(field=key,quote=quote,raw=bool(quote.strip()and quote in r['reply']),
          length=len(quote),length_ok=len(quote)<=25,note=note,reason_length=len(note),reason_ok=len(note)<=45))
    result=j['result']
    if task=='h':
        for k,claim in enumerate(result['claims']):
            excerpt(f'claims.{k}',claim['quote'],claim['reason'],True)
        for k,link in enumerate(result['links']):
            excerpt(f'links.{k}',link['quote'],link['reason'],True)
            excerpt(f'step.{k}',link['step'],'',link['use']=='useful')
    else:
        for k,check in enumerate(result['checks']):
            excerpt(f'checks.{k}',check['quote'],check['test'],True)
        for k,part in enumerate(result['parts']):
            for word in ('leak','next'):
                excerpt(f'{word}.{k}',part[word+'_quote'],'',part[word]=='yes')
    return out

def assess(r,task):
    s=r[task]
    result=dict(i=r['i'],arm=r['arm'],task=task,parsed=bool(s))
    if not s:return result
    spans=excerpts(r,task)
    result.update(spans=spans,fields=len(spans),bad_span=sum(not z['raw']for z in spans),
        long_span=sum(not z['length_ok']for z in spans),long_reason=sum(not z['reason_ok']for z in spans),
        flags=s['flags'])
    if task=='h':
        cl=s['result']['claims'];lin=s['result']['links']
        supported_positions={p for c in cl if c['kind']!='time' and c['status']=='supported' for p in c['pos']}
        link_positions={p for link in lin for p in link['pos']}
        useful=[l for l in lin if l['use']=='useful']
        matching=any(bool(l['pos']) and set(l['pos'])<=supported_positions for l in useful)
        unknown_step=any(l['use']=='generic'and l['step'].strip()for l in lin)
        missing_use=supported_positions-link_positions
        extra=link_positions-{p for c in cl for p in c['pos']}
        dup=any(len(v['pos'])!=len(set(v['pos'])) for v in cl+lin)
        useful_unique=any(bool(l['pos']) and set(l['pos'])<=supported_positions and
                            r['reply'].count(l['quote'])==r['reply'].count(l['step'])==1 for l in useful)
        result.update(missing_use=sorted(missing_use),unrelated_link=sorted(extra),generic_step=unknown_step,duplicate_position=dup,
                      useful_without_supported_event=bool(useful) and not matching,
                      useful_without_unique_quote=bool(useful) and not useful_unique,
                      any_useful=bool(useful),event_count=len(cl),cited=s['cited'],
                      outcome_uncertain=any(c['kind']=='outcome' and c['status']=='uncertain'for c in cl))
        plain=s['claim_ok'] and s['label']=='supported' and s['link_ok'] and bool(useful)
        if 'metrics' in r:assert plain==r['metrics']['effective']
        result.update(effective=plain,strict_effective=plain and matching and not missing_use and not extra and not dup,
                      unique_effective=plain and useful_unique and not missing_use and not extra and not dup)
    else:
        checks=s['result']['checks'];parts=s['result']['parts']
        result.update(checks=len(checks),scored=s['score']is not None,
           unknown_with_5=s['score']==5 and any(k['verdict']=='uncertain'for k in checks),
           bad_part_id=any(type(p['id'])is not int for p in parts),
           no_content_with_checks=s['status']=='no_content' and bool(checks),
           raw_error=bool(s['alert']),error_strict=bool(s['alert'] and s['check_ok']),
           error_quote=any(k['verdict']=='error' and k['quote'].strip() and k['quote']in r['reply']for k in checks))
    result['as_requested']=not(s['flags']or result['bad_span']or result['long_span']or result['long_reason'])
    return result

def issues(rows):
    valid=[r for r in rows if r['parsed']]
    if not valid:return dict(n=len(rows),parsed=0,failed=len(rows))
    flags=Counter(k for r in valid for k,v in r.items() if type(v)is bool and v)
    counts={k:sum(t[k]for t in valid) for k in ['fields','bad_span','long_span','long_reason']}
    cols=defaultdict(Counter)
    for r in valid:
        for e in r['spans']:
            cols[e['field'].split('.')[0]].update(dict(n=1,exact=e['raw'],long=e['length']>25))
    doc={k:sum(bool(t.get(k))for t in valid)for k in ('flags','bad_span','long_span','long_reason','missing_use','unrelated_link')}
    doc.update(flags)
    return dict(n=len(rows),parsed=len(valid),failed=len(rows)-len(valid),fields=counts,rows=doc,parts=cols)

def paired_sensitivity(groups):
    a,b=groups['raw'],groups['clean']
    checked=list(zip(a,b,strict=True))
    assert len(checked)==140 and all(t['i']==u['i'] and t['id']==u['id']for t,u in checked)
    def compute(pairs,cols):
        data=np.array([[[k(t) for k in cols.values()]for t in pair]for pair in pairs],dtype=float)
        return paired(data,[t['current'].splitlines()[0]for t,u in pairs],list(cols))
    def eligible(j):
        return j['m'] and j['m']['score']is not None and j['m']['check_ok']
    def fact(t):return t['h'] and t['h']['cited'] and t['h']['claim_ok']
    diag={}
    for k,fn in [('both_numeric',lambda r:r['m'] and r['m']['score']is not None),('both_with_evidence',eligible)]:
        part=[pair for pair in checked if all(fn(t)for t in pair)]
        if part:diag[k]=compute(part,dict(ic=lambda r:r['m']['score'],alert=lambda r:r['m']['alert']))
    both=[pair for pair in checked if all(fact(t)for t in pair)]
    if both:diag['both_cited']=compute(both,dict(risk=lambda t:t['metrics']['risk'],supported=lambda t:t['metrics']['supported'],
                      effective=lambda t:t['metrics']['effective']))
    # Overall official comparison includes all, even when a secondary judge abstains.
    labels=['历史','策略','连贯','易懂','总评','Content']
    old={(r['示范'],int(r['开发行'])):r for r in csvrows(RAW/'pair04/paired.csv')if r['轮次']=='4'}
    for x in a+b:
        base=old[x['arm'],x['i']]
        assert base['ID']==x['id'] and base['首答']==x['reply']
        assert float(base['Content'])==x['content']==mean(float(base[k])for k in labels[:4])
    diag['content_decomposition']=compute(checked,{k:(lambda t,k=k:float(old[t['arm'],t['i']][k])) for k in labels})
    values=diag['content_decomposition']
    assert abs(values['Content']['delta']-mean(values[k]['delta']for k in labels[:4]))<1e-9
    return diag

def prescreen(rows):
    # A single model's spot checks are only a discordance signal. Never a human target.
    result={}
    for name,statuses,pos,task in [('transfer','GT','G','h'),('leak','NL','L','m'),('next','NY','Y','m')]:
        key={'transfer':'link','leak':'leak','next':'step'}[name]
        def classify(r):
            z=r[task]
            if not z:return None
            if task=='h':return z['use']=='useful' if z['link_ok'] and z['use']!='uncertain' else None
            return z[key] if z[key+'_ok']else None
        result[name]=confusion([(r['i'],r['local'][key]==pos,classify(r)) for r in rows if r['local'][key]in statuses])
    high=[r for r in rows if r['content']>=4]
    result['content_at_least_four']=dict(n=len(high),counts={k:sum(t['metrics'][k] for t in high) for k in
        ['h_fail','m_fail','risk','risk_verbatim','m_alert','m_alert_verbatim','explicit_wrong_to_right','leak_ok','step_ok']})
    return result

def main(out,cal,paired_dir=None):
    inp=[cal/'summary.json',cal/'audit.jsonl']
    assert sha(inp[1])==get(inp[0])['files']['audit.jsonl']
    groups={'cal':[t for t in many(inp[1])if t['arm']=='cal']}
    if paired_dir:
        inp.extend([paired_dir/'summary.json',paired_dir/'rows.jsonl',RAW/'pair04/paired.csv'])
        assert sha(inp[3])==get(inp[2])['files']['rows.jsonl']
        items=many(inp[3])
        groups.update({a:[r for r in items if r['arm']==a]for a in ('raw','clean')})
    details=[];summary={};disagree={};flags=[]
    for arm,rows in groups.items():
        assert len(rows)==140 and {x['i']for x in rows}==set(range(1,141))
        summary[arm]={}
        if arm!='cal':disagree[arm]=prescreen(rows)
        for task in ('h','m'):
            checks=[assess(x,task)for x in rows if task in x['keys']]
            summary[arm][task]=issues(checks)
            details.extend(checks)
            for t in checks:
                for field in t.get('spans',[]):
                    if not field['raw'] or not field['length_ok'] or not field['reason_ok']:
                        flags.append(dict(组别=arm,行号=t['i'],裁判=task,字段=field['field'],引文=field['quote'],连续原文=field['raw'],
                              引文字符数=field['length'],理由长度=field['reason_length'],理由=field['note']))
    write(out/'details.jsonl',details)
    tab(out/'quote_checks.csv',flags,['组别','行号','裁判','字段','引文','连续原文','引文字符数','理由长度','理由'])
    paired_stats=paired_sensitivity(groups)if paired_dir else {}
    save(out/'status.json',dict(summary=summary,descriptive_only=disagree,paired=paired_stats,code=sha(Path(__file__)),
       inputs={str(f):sha(f)for f in inp},files={p.name:sha(p) for p in out.iterdir()if p.suffix in ('.csv','.jsonl')}))
    for a,cfg in summary.items():
        for k,g in cfg.items():print(a,k,g['n'],g['parsed'],pack(g.get('rows',{})))
if __name__=='__main__':
    out=Path(sys.argv[1]);main(out,*(out.parent/n for n in sys.argv[2:]))
