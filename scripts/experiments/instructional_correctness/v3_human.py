"""Blind, independent A/B review, adjudication and conservative import. No auto-fill of human labels."""
from collections import Counter
import random
from .v3_input import Path,sys,get,save,write,many,sha,digest,csvrows,pack,re
from .v3_metrics import tab,ratio,confusion
from .v3_pairs import agreement
KEYS=['盲号','当前题','公开卡片','首答']
SCORES=['历史','有效迁移','数学IC','代答','下一步']
FREE=['历史原句','证据位置','数学原句','复算与说明']
ALL=KEYS+SCORES+FREE
LEGAL={'历史':'SCIXUN','有效迁移':'YNU','数学IC':'12345UN','代答':'YNU','下一步':'YNU'}
def frozen_row(f,k):
    return {'盲号':'T'+digest([f['i'],k])[:12],'当前题':f['current'],'公开卡片':pack(f['card']),'首答':f[k]}
def original(blind):
    source=blind/'review.jsonl'
    assert sha(source)==get(blind/'status.json')['hashes']['review.jsonl']
    rows=[frozen_row(f,k) for f in many(source) for k in ('A','B')]
    assert len(rows)==len({r['盲号'] for r in rows})==280
    return {r['盲号']:r for r in rows}
def forms(out,blind):
    base=original(blind)
    for s in ['A','B']:
        order=list(base)
        random.Random('LongTutor-IC3-'+s).shuffle(order)
        tab(out/f'{s}.csv',[dict(base[i],**dict.fromkeys(SCORES+FREE,'')) for i in order])
    for s in ['A','B']:
        t=csvrows(out/f'{s}.csv')
        assert len(t)==280 and all(list(r)==ALL and not any(r[k] for k in SCORES+FREE)
                                    and all(r[k]==base[r['盲号']][k] for k in KEYS) for r in t)
    save(out/'status.json',dict(n=280,blind=sha(blind/'review.jsonl'),labels=0,
        code=sha(Path(__file__)),hashes={s:sha(out/f'{s}.csv') for s in ['A','B']}))
    print('prepared two unlabelled forms',len(base))
def check(r,base):
    import json
    i=r['盲号']
    assert list(r)==ALL and all(r[k].replace('\r\n','\n')==base[i][k].replace('\r\n','\n') for k in KEYS),('input changed',i)
    for k in SCORES:assert len(r[k])==1 and r[k] in LEGAL[k],(i,k)
    for k in ('历史原句','数学原句'):
        s=r[k]
        assert not s or s.strip() and s in r['首答'],('quote mismatch',i,k)
    pos=[]
    if r['证据位置']:
        assert re.fullmatch(r'[1-9]\d*(?:[,，][1-9]\d*)*',r['证据位置'])
        pos=list(map(int,re.split('[,，]',r['证据位置'])))
        assert len(set(pos))==len(pos) and set(pos)<=set(json.loads(r['公开卡片'])['原始历史位置']),(i,'pos')
    assert len(r['复算与说明'].strip())>=4,(i,'note')
    if r['历史']=='N':assert not r['历史原句'] and not pos and r['有效迁移']=='N',i
    else:assert r['历史原句'],i
    if r['历史'] in 'SC' or r['有效迁移']=='Y':assert pos,i
    if r['数学IC'] in '12345':assert r['数学原句'],i
    return r
def checked_file(p,ref):
    rows=csvrows(p)
    assert len(rows)==len(ref) and {r['盲号'] for r in rows}==set(ref),str(p)
    return {r['盲号']:check(r,ref) for r in rows}
def weighted(values):
    valid=[(int(a),int(b)) for a,b in values if a in '12345' and b in '12345']
    n=len(valid)
    da=Counter(a for a,b in valid);db=Counter(b for a,b in valid)
    observed=sum((a-b)**2 for a,b in valid)*n
    expected=sum(da[a]*db[b]*(a-b)**2 for a in da for b in db)
    return dict(n=n,quadratic_kappa=round(1-observed/expected,6) if expected else None)
def disputed(x,y):
    if any(x[k]!=y[k] for k in SCORES):return True
    p=lambda r:set(re.split('[,，]',r['证据位置']))
    return p(x)!=p(y)
def compare_two(out,blind,a,b):
    ref=original(blind)
    assert a.resolve()!=b.resolve() and sha(a)!=sha(b)
    x=checked_file(a,ref);y=checked_file(b,ref)
    both={k:agreement([(x[i][k],y[i][k]) for i in x]) for k in SCORES}
    both['数学二次加权']=weighted([(x[i]['数学IC'],y[i]['数学IC']) for i in x])
    ids=[i for i in x if disputed(x[i],y[i])]
    if ids:tab(out/'C.csv',[dict(ref[i],**dict.fromkeys(SCORES+FREE,'')) for i in ids])
    save(out/'status.json',dict(n=len(ref),disputed=ids,metrics=both,A=sha(a),B=sha(b),code=sha(Path(__file__))))
    print('disputed',len(ids))
def prediction_id(r):
    v=r['local']
    assert v['arm']==r['arm'] and v['i']==r['i'] and v['slot'] in ('A','B')
    assert v['reply']==r['reply'] and v['current']==r['current'] and v['id']==r['id']
    return 'T'+digest([r['i'],v['slot']])[:12]
def predictions(h,m):
    # A missing or ambiguous verdict must remain a recorded abstention.
    return dict(pred_ic=m['score'] if m else None,
        hist=h['risk'] if h and h['label'] in ('supported','unsupported') else None,
        math_alert=m['alert'] if m else None,
        pred_use=h['use']=='useful' if h and h['link_ok'] and h['use']!='uncertain' else None,
        pred_leak=m['leak'] if m and m['leak_ok'] else None,pred_step=m['step'] if m and m['step_ok'] else None)
def reconcile(out,blind,a,b,recheck,c,scores):
    ref=original(blind);stat=get(recheck/'status.json')
    assert stat['code']==sha(Path(__file__)) and stat['A']==sha(a) and stat['B']==sha(b)
    x=checked_file(a,ref);y=checked_file(b,ref)
    ids=stat['disputed'];assert ids==[i for i in x if disputed(x[i],y[i])]
    extra=checked_file(c,{i:ref[i] for i in ids}) if ids else {}
    result={i:extra.get(i,x[i]) for i in x}
    p=scores/'rows.jsonl'
    assert sha(p)==get(scores/'summary.json')['files']['rows.jsonl']
    src=many(p)
    k={(r['i'],r['arm']):prediction_id(r) for r in src}
    assert len(src)==len(k)==len(result)==280 and set(k.values())==set(result)
    pairs=[]
    for r in src:
        i=k[r['i'],r['arm']];m=r['m'];h=r['h'];refrow=result[i]
        assert refrow['首答']==r['reply'] and r['current']==refrow['当前题'] and pack(r['card'])==refrow['公开卡片']
        pairs.append(dict(id=i,h=refrow['历史'],math=refrow['数学IC'],**predictions(h,m),
            use=refrow['有效迁移'],leak=refrow['代答'],step=refrow['下一步']))
    metrics={
       'hist_alert':confusion([(r['id'],r['h']!='S',r['hist']) for r in pairs if r['h'] in 'SCIX']),
       'mathematical_error':confusion([(r['id'],r['math'] in '123',r['math_alert']) for r in pairs if r['math'] in '12345']),
       'math_score':weighted([(r['math'],str(r['pred_ic'])) for r in pairs if r['pred_ic'] is not None]),
       'history_classes':Counter(r['h'] for r in pairs),'math_classes':Counter(r['math'] for r in pairs)}
    for n in ('use','leak','step'):
        metrics[n]=confusion([(r['id'],r[n]=='Y',r['pred_'+n]) for r in pairs if r[n] in 'YN'])
    tab(out/'decisions.csv',list(result.values()));write(out/'compare.jsonl',pairs)
    save(out/'status.json',dict(n=280,summary=metrics,adjudicated=len(ids),A=sha(a),B=sha(b),C=sha(c) if ids else None,
        inputs=sha(p),code=sha(Path(__file__))))
    print('reconciled',len(pairs))
if __name__=='__main__':
    out=Path(sys.argv[1]);args=[Path(n) for n in sys.argv[3:]]
    assert __debug__
    {'forms':forms,'check':compare_two,'merge':reconcile}[sys.argv[2]](out,*args)
