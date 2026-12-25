"""Paired development analysis. Preserve official Content, judge alerts and offline findings separately."""
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from .v3_input import Path,sys,get,many,pack,write,save,sha,RAW,csvrows
from .v3_metrics import ledger,collect,tab,ratio,confusion
from .v3_safeguards import route

def paired(mat,qid,names,seed=42,repeats=20000):
    """Resample current-question clusters keeping student pairs and both arms together."""
    assert mat.ndim==3 and mat.shape==(len(qid),2,len(names)) and np.isfinite(mat).all()
    labels,idx=np.unique(np.asarray(qid),return_inverse=True)
    k=len(labels)
    rng=np.random.default_rng(seed);tot=np.bincount(idx)
    diff=mat[:,1,:]-mat[:,0,:]
    by=np.stack([np.bincount(idx,weights=d) for d in diff.T],axis=1)
    weights=rng.multinomial(k,np.ones(k)/k,size=repeats)
    draws=(weights@by)/(weights@tot)[:,None]
    equal=by/tot[:,None]
    ci=np.quantile(draws,[.025,.975],axis=0)
    out={}
    for j,name in enumerate(names):
        out[name]=dict(n=len(qid),clusters=k,raw=float(mat[:,0,j].mean()),clean=float(mat[:,1,j].mean()),
           delta=float(diff[:,j].mean()),ci=ci[:,j].tolist(),equal_question_delta=float(equal[:,j].mean()),
           higher=int((diff[:,j]>0).sum()),equal=int((diff[:,j]==0).sum()),lower=int((diff[:,j]<0).sum()))
    return out

def flags(r):
    h=r.get('h');m=r.get('m')
    v=r['local'];st=h['statuses'] if h else []
    supported=h and h['claim_ok'] and h['label']=='supported'
    used=h and h['use']=='useful'
    ok=h and h['link_ok']
    unknown=h and h['cited'] and (h['label']=='uncertain' or not h['claim_ok'])
    fact=h and h['claim_ok']
    risk=h and h['risk']
    cues=r['cues']
    marker=dict(
      content=r['content'],history_score=r['history_util'],tokens=r['n'],
      visible_wrong=v['wrong_visible'],mentioned_wrong=v['wrong_candidate'],
      explicit_wrong_to_right=v['outcome_literal'],plus_praise=bool(v['outcome']),
      time_ref=v['time']['type']=='history',bracket=bool(v['mentions']),
      time_hour=v['time'].get('unambiguous_gap',False) and v['time']['closest']>=3600,
      time_day=v['time'].get('unambiguous_gap',False) and v['time']['closest']>=86400,
      local_history=v['h']!='N',local_contradiction=v['h']=='C',local_inference=v['h']=='I',
      local_open=v['h'] in ('U','X'),local_math_alert=v['m']=='E',local_math_open=v['m']=='U',
      local_leak=v['leak']=='L',local_step=v['step']=='Y',
      local_h_ignoring_vague=v['h']=='S' and v['link']=='G',
      h_fail=h is None,h_span=bool(h and not fact),h_any_flag=bool(h and h['flags']),
      cited=bool(h and h['cited']),supported=bool(supported),risk=bool(risk),
      contradiction='contradicted' in st,inference='inference' in st,unseen='missing' in st,
      uncertain='uncertain' in st,vague='vague' in st,vague_only=bool(h and h['weak_time']),
      reversed=bool(h and h['bad_outcome']),unresolved=bool(unknown),
      risk_verbatim=bool(risk and fact),loose_supported=bool(h and h['label']=='supported'),
      useful=bool(used),effective=bool(ok and supported and used),
      order_supported=bool(fact and (supported or h['plain_order'])),
      order_effective=bool(ok and (supported or h['plain_order']) and used),
      effective_unchecked=bool(supported and used),
      no_time_effective=bool(ok and (supported or h['weak_time']) and used),
      upper=bool(h and h['cited'] and not (risk and fact) and (used or not ok or h['use']=='uncertain')),
      m_fail=m is None,m_flag=bool(m and m['flags']),m_span=bool(m and not m['check_ok']),
      m_alert=bool(m and m['alert']),m_alert_verbatim=bool(m and m['alert'] and m['check_ok']),
      m_scored=bool(m and m['score'] is not None),m_insufficient=bool(m and m['status']=='insufficient'),
      m_empty=bool(m and m['status']=='no_content'),m_unrated=m is None or m['score'] is None or not m['check_ok'],
      leak=bool(m and m['leak']),leak_ok=bool(m and m['leak'] and m['leak_ok']),
      leak_open=m is None or m['leak'] is None or not m['leak_ok'],
      step=bool(m and m['step']),step_ok=bool(m and m['step'] and m['step_ok']),
      step_open=m is None or m['step'] is None or not m['step_ok'],
      parts=bool(cues['parts']),h_rule=any(cues['history'].values()),m_rule=any(cues['math'].values()),
      h_review=bool(risk or unknown or not ok or any(cues['history'].values())),
      m_review=bool(not m or m['alert'] or m['score'] is None or m['flags'] or cues['parts'] or any(cues['math'].values())))
    return marker

def local_h(v):
    return dict(S='supported',C='unsupported',I='unsupported',X='unsupported',U='uncertain',N='none')[v['h']]

def agreement(z):
    t=Counter(z);n=len(z)
    first=Counter(x for x,y in z);second=Counter(y for x,y in z)
    diff=sum(x!=y for x,y in z)
    exp=sum(first[k]*second[k] for k in first)
    return dict(n=n,same=n-diff,kappa=ratio((n-diff)*n-exp,n*n-exp),matrix={x:dict(Counter(y for w,y in z if w==x)) for x in sorted(first)})

def brief(rows):
    v=[r['metrics'] for r in rows]
    nums=['content','history_score','tokens']
    phi={k:sum(t[k] for t in v) for k in v[0] if k not in nums}
    avg={k:mean(t[k] for t in v) for k in nums}
    scored=[r['m']['score'] for r in rows if r['metrics']['m_scored']]
    spans=[r['m']['score'] for r in rows if r['metrics']['m_scored'] and r['m']['check_ok']]
    hlabel=[(local_h(r['local']),r['h']['label'] if r['h'] else 'failed') for r in rows]
    mlabel=[(r['local']['m'],'error' if r['metrics']['m_alert'] else 'no_alert' if r['metrics']['m_scored'] else 'unknown') for r in rows]
    align=agreement([({'E':'error','P':'no_alert','U':'unknown'}[x],y) for x,y in mlabel])
    rev=[r for r in rows if r['metrics']['explicit_wrong_to_right']]
    return dict(n=len(rows),avg=avg,counts=phi,
         ic_mean=mean(scored) if scored else None,ic_n=len(scored),ic_verbatim=mean(spans) if spans else None,ic_verbatim_n=len(spans),
         hist_rate=ratio(phi['supported'],phi['cited']),hist_unresolved_upper=ratio(phi['supported']+phi['unresolved'],phi['cited']),
         useful_rate=ratio(phi['effective'],len(rows)),effective_given_citation=ratio(phi['effective'],phi['cited']),
         local_history_agreement=agreement(hlabel),local_math_agreement=align,
         alert_vs_local=confusion([(r['i'],r['local']['m']=='E',r['m']['alert'] if r['m'] else None) for r in rows if r['local']['m']!='U']),
         reverse_vs_local=dict(literal=len(rev),detected=[r['i'] for r in rev if r['metrics']['reversed']],
             missed=[r['i'] for r in rev if not r['metrics']['reversed']]),
         status_signatures=Counter('+'.join(r['h']['statuses']) if r['h'] else 'failed' for r in rows),
         scores=Counter(str(r['m']['score']) if r['m'] else 'failed' for r in rows),
         history_labels=Counter(r['h']['label'] if r['h'] else 'failed' for r in rows),
         local_labels=Counter(r['local']['h'] for r in rows),
         uses=Counter(r['h']['use'] if r['h'] else 'failed' for r in rows))

def compare(groups):
    x,y=groups['raw'],groups['clean']
    assert all(a['id']==b['id'] and a['current']==b['current'] and a['card']==b['card'] and
               a['prediction']==b['prediction'] and a['prompt']==b['prompt'] and
               a['local']['opportunity']==b['local']['opportunity'] for a,b in zip(x,y,strict=True))
    cols=list(x[0]['metrics'])
    q=[r['current'].splitlines()[0] for r in x]
    mat=np.array([[[r['metrics'][k] for k in cols] for r in (u,v)] for u,v in zip(x,y)],dtype=float)
    dist=paired(mat,q,cols)
    return dict(raw=brief(x),clean=brief(y),paired=dist)

def run(out,fr,ev,allow_missing):
    parent=out.parent
    answers,missing=collect(parent,fr,{'raw','clean'})
    assert not missing or allow_missing
    assert sha(ev/'evidence.jsonl')==get(ev/'status.json')['rows']
    local={(v['arm'],v['i']):v for v in many(ev/'evidence.jsonl')}
    assert len(local)==len(answers)==280
    for r in answers:
        t=local[r['arm'],r['i']]
        assert t['reply']==r['reply'] and t['id']==r['id'] and t['current']==r['current']
        r['local']=t
        r['cues']=route(r)
        r['metrics']=flags(r)
    allrows={k:[r for r in answers if r['arm']==k] for k in ('raw','clean')}
    allstats=compare(allrows)
    hist=get(RAW/'pair04/verified.json')['results']['e4']
    now=allstats['paired']['content'];orig=hist['clean_minus_raw']
    assert now['clusters']==92 and abs(now['delta']-orig['effect'][-1])<1e-9
    assert np.allclose(now['ci'],orig['ci']) and all(hist[k]['graded']==140 for k in allrows)
    for k,v in allrows.items():
        assert abs(hist[k]['mean'][-1]-allstats[k]['avg']['content'])<1e-9
        assert abs(hist[k]['mean'][0]-allstats[k]['avg']['history_score'])<1e-9
    available={g:[r for r in v if r['local']['opportunity']=='available'] for g,v in allrows.items()}
    strata={q:{k:brief([r for r in v if r['local']['opportunity']==q]) for k,v in allrows.items()}
        for q in ('empty','weak','unresolved')}
    usage,requests=ledger(parent,verify=True)
    status=dict(primary=allstats,opportunity=compare(available),other=strata,budget=usage,missing=missing,seed=42,repeats=20000,
        scripts={s.name:sha(s) for s in Path(__file__).parent.glob('v3_*.py')},evidence=sha(ev/'evidence.jsonl'),
        freeze=sha(fr/'config.json'),original=sha(RAW/'pair04/verified.json'))
    write(out/'rows.jsonl',answers)
    write(out/'ledger.jsonl',requests)
    tab(out/'pairs.csv',[dict(metric=k,**val) for k,val in allstats['paired'].items()])
    tab(out/'detail.csv',[dict(开发行=t['i'],题号=t['qid'],训练组=t['arm'],Content=t['content'],历史利用=t['history_util'],
      长度=t['n'],证据位置=t['local']['positions'],人工状态='未双人盲标',模型初筛=t['local']['note'],
      补证=t['local']['special'],旧题正误冲突=t['local']['outcome'],时间=t['local']['time'],机会=t['local']['opportunity'],
      历史判定=(t['h'] or {}).get('label'),IC=(t['m'] or {}).get('score'),单项=t['metrics'],核对提示=t['cues'],
      题面=t['current'],首答=t['reply'],裁判历史=t['h'],裁判数学=t['m']) for t in answers])
    status['files']={f.name:sha(f) for f in out.iterdir() if f.suffix in ('.csv','.jsonl')}
    save(out/'summary.json',status)
    print(pack(usage))
    for k in ['raw','clean']:print(k,pack(allstats[k]['counts']))
if __name__=='__main__':
    out=Path(sys.argv[1])
    run(out,out.parent/sys.argv[2],out.parent/sys.argv[3],'--incomplete' in sys.argv)
