"""Separate check of numerical claims about prior questions. No change to the primary labels."""
from .common import *
from . import release_join as first
from .deploy import audited
from .score import paired
from datetime import datetime
from collections import Counter,defaultdict
import re,random
PLAN='新旧题复述核对约定.md'
MARK=re.compile(r'[\[【](\d+)[\]】]')
WORD=re.compile('这道题|这次|现在|这回|今天|眼前|当前')
def digits(t):return sorted(set(re.findall('[0-9]+',t)))
def delta(a,b):
    return (datetime.fromisoformat(a)-datetime.fromisoformat(b)).total_seconds()
def extract(text,q,cards,events,cutoff):
    snippet=WORD.split(text,maxsplit=1)[0][:112]
    marks=list(MARK.finditer(snippet))
    if len(marks)!=1:return None
    m=marks[0];old=m.group(1)
    relevant=[c for c in cards if c['q']==old]
    if old==q or not relevant:return None
    times=[v['time'] for v in relevant];visible=max(times)
    full=[e['t'] for e in events if e['q']==old and e['t']<cutoff]
    assert visible in full and all(t in full for t in times)
    gap=delta(cutoff,visible);last=delta(cutoff,max(full))
    assert gap>=last>0
    recent=bool(re.search(r'刚才[^。！？?！\n]{0,12}$',snippet[:m.start()]))
    part=''.join(snippet.split())
    return dict(old=old,visible=visible,latest=max(full),seconds=gap,seconds_all=last,excerpt=part,
           numeric=bool(digits(MARK.sub('',part))),recent=recent,day=recent and gap>86400,week=recent and gap>604800,
           day_all=recent and last>86400,week_all=recent and last>604800)

def mask(out,claims,release,*prior):
    z=read(use(release,'info.json'));assert z['seal']==first.SEAL and z['api']==0 and z['deploy']=='deploy01'
    assert sha(first.external('lock01','bank.jsonl'))=='4425267e06086a56e5cf910bb827bd6c8df491696d877e4fa722eb28fa2f66d1'
    bank={v['q']:v['body'] for v in rows(first.external('lock01','bank.jsonl'))}
    raw=rows(use('endpoint02','public.jsonl'));g=rows(audited('events.jsonl'))
    release_by={t['idx']:t for t in rows(use(release,'samples.jsonl')) if t['role']=='dev'}
    assert len(release_by)==len(raw)==140
    sources={};history={}
    for t in raw:
        i=t['idx'];r=release_by[i]
        assert raw[i]==t and (t['id'],t['q'],t['time'])==(r['id'],r['q'],r['cutoff'])
        u=t['u'];events=g[199*(u-1):199*u];assert all(v['u']==u for v in events)
        car=json.loads(t['harness'][1]['content'].split('\n学情记录\n')[1].split('\n预测诊断：')[0])['可引用历史']
        note=defaultdict(list)
        for x,h in zip(car,t['cards'][1],strict=True):
            assert x.startswith('['+h['q']+']\n') and '时间: '+h['time'] in x
            note[h['q']].append(x.split('\n知识点: ')[0].split('\n',1)[-1])
        sources[i]=note;history[i]=events
    tagged={}
    for f in prior:
        for x in rows(use(f,'keyed.jsonl')):
            assert x['signature'] not in tagged;tagged[x['signature']]=x
    links=[];items={};known=set()
    for v in rows(use(claims,'samples.jsonl')):
        if v['field'] not in ('H','J'):continue
        i=v['idx'];t=raw[i]
        assert (v['id'],v['u'],v['q'])==(t['id'],t['u'],t['q']) and v['cards']==1
        q=v['q'];g=extract(v['contents'],q,t['cards'][1],history[i],t['time'])
        uid=None
        if g and g['numeric']:
            assert v['history']==1
            old=g['old'];body=sources[i][old]
            assert len(set(body))==1 and old in bank and q in bank
            fields=dict(q=q,old=old,excerpt=g['excerpt'],current=bank[q],prior=bank[old],shown=body[0])
            uid=hashstr(json.dumps(fields,ensure_ascii=False,sort_keys=True))
            if uid in tagged:
                assert fields==tagged[uid]['fields'];known.add(uid)
            else:items[uid]=fields
        links.append(dict(idx=i,q=q,cluster=v['cluster'],variant=v['variant'],id=v['id'],history=v['history'],
          quote=v['quote'],finished=v['finished'],error=v['error'],image=v['image'],signature=uid,record=g))
    assert all(v==140 for v in Counter(x['variant'] for x in links).values()) and len(links)>0
    keys=sorted(items);random.Random(1218).shuffle(keys)
    lines(out/'unread.jsonl',[dict(code=i,signature=k,fields=items[k]) for i,k in enumerate(keys)])
    lines(out/'samples.jsonl',links)
    m=dict(claims=claims,release=release,prior=list(prior),plan=sha(ROOT/PLAN),api=0,updates=0,n=len(links),
         candidates=sum(bool(t['signature']) for t in links),known=len(known),new=len(keys),sha=sha(out/'unread.jsonl'))
    write(out/'info.json',m);print(m)
def grade(out,stage,codes):
    m=read(use(stage,'info.json'));items=rows(use(stage,'unread.jsonl'))
    text=(DATA/(codes+'.txt')).read_text('utf8')
    raw=text.strip().splitlines()
    assert raw[0]==m['sha']==sha(use(stage,'unread.jsonl')) and m['plan']==sha(ROOT/PLAN)
    marks={}
    for row in raw[1:]:
        begin,*vs=row.split()
        for j,x in enumerate(vs,int(begin)):
            tag,_,note=x.partition('/')
            assert tag in ('P','U','E') and (tag=='P' or note) and j not in marks
            marks[j]=(tag,note)
    assert sorted(marks)==list(range(m['new']))
    unique=[]
    for i,x in enumerate(items):
        assert x['code']==i
        t=x['fields'];s=t['excerpt'];numbers=set(digits(MARK.sub('',s)))
        both=sorted(numbers&set(digits(t['current']))-set(digits(t['prior'])))
        unique.append(dict(**x,tag=marks[i][0],why=marks[i][1],only_current=both))
    (out/'review.txt').write_text(text,'utf8');lines(out/'keyed.jsonl',unique)
    prior=[v for f in m['prior'] for v in rows(use(f,'keyed.jsonl'))]
    by={x['signature']:x for x in unique+prior};assert len(by)==len(unique)+len(prior)
    obs=[];group=defaultdict(dict)
    for v in rows(use(stage,'samples.jsonl')):
        y=by.get(v['signature']);z=v['record']
        assert bool(v['signature'])==bool(y)
        error=int(bool(y) and y['tag']=='E');mixed=int(error and bool(y['only_current']))
        row=dict(**v,tag=y['tag'] if y else None,why=y['why'] if y else '',mistake=error,mixed=mixed,
            possible=int(bool(y) and y['tag']=='U'),checked=int(bool(y)),leading=int(bool(z)),
            math_pass=int(error and bool(v['finished'])),math_fact_pass=int(error and bool(v['finished']) and not v['quote']),
            **{k:int(bool(z) and z[k]) for k in ('recent','day','week','day_all','week_all')})
        obs.append(row);group[v['variant']][v['idx']]=row
    keys='history leading recent day week day_all week_all checked mistake possible mixed math_pass math_fact_pass'.split()
    results={k:{a:sum(x[a] for x in v.values()) for a in keys} for k,v in group.items()}
    changes={}
    for field in 'HJ':
        for a,b in [('live','fixed'),('lesson','neutral'),('lesson','live'),('live','ce')]:
            data=[]
            for seed in ('42','314'):
                x,y=(f+'_'+seed+'@'+field for f in (a,b))
                if x not in group or y not in group:continue
                for i,r in group[x].items():
                    t=group[y][i];assert r['id']==t['id'] and r['q']==t['q']
                    data.append(dict(q=r['q'],cluster=r['cluster'],**{k:r[k]-t[k] for k in keys}))
            if data:changes[a+'-'+b+'@'+field]=paired(data,keys)
    lines(out/'samples.jsonl',obs)
    write(out/'report.json',dict(meta=m,stats=results,diffs=changes,api=0,steps=0))
    print('keys',len(by),'labels',Counter(x['tag'] for x in unique))
    for k,v in results.items():print(k,*[v[j] for j in keys])
def run(out,mode,*args):{'mask':mask,'grade':grade}[mode](out,*args)
