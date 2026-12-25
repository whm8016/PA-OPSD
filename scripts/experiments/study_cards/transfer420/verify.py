"""Read the raw public student records again, independently of the extractor and ranker."""
from collections import Counter,defaultdict
from datetime import datetime as dt
import csv,json,sys,re,shutil
from .retrieve import OUT,BASE,SOURCE,P,read,save,sha
from .build import schemas,compare,retrieve_structure

def verify(d,dest):
    stats=json.loads((d/'status.json').read_text(encoding='utf8'))
    for root,k in [(d,'files'),(BASE.parent.parent,'inputs')]:
        for file,v in stats[k].items():assert sha(root/file)==v
    src=read(SOURCE)
    orig={(x['old'],x['current']):x for x in read(P/'pairs.jsonl')}
    seq=read(P/'train420.jsonl');prefix=read(OUT/'index01/prefix.jsonl')
    w=d/'teacher_only'; generated=read(w/'train420.jsonl')
    prof,rules=schemas()
    pairs=read(w/'pairs.jsonl')
    pg={(x['old'],x['current']):x for x in pairs}
    items={x['q']:x for x in read(w/'items.jsonl')}
    assert len(pg)==len(pairs) and len(orig)==591 and orig.keys()<=pg.keys()
    assert len(src)==len(generated)==len({x['sample_id'] for x in generated})==420
    assert sum(z['kind']=='局部步骤' for z in orig.values())==488
    assert sum(z['kind']=='同簇复现' for z in orig.values())==5
    assert all(pg[k]['kind']=='同构' for k,z in orig.items() if z['kind']=='同簇复现')
    assert all(pg[k]['kind']=='暂停' for k,z in orig.items() if z['kind']=='暂停使用')
    for file,n in [('420条匹配前后.csv',420),('原591对逐对核查.csv',591),('补查候选.csv',len(pg)-591)]:
        with (d/file).open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f));assert len(rows)==n
            if n!=420:
                ks={(x['旧题'],x['当前题']) for x in rows}
                assert ks==(set(orig) if n==591 else set(pg)-set(orig))
                for x in rows:assert x['复核']==pg[x['旧题'],x['当前题']]['kind']
            else:
                assert [z['新首选'] or None for z in rows]==[z['selected'] for z in generated]
    ev=read(w/'evidence.jsonl');em={(z['row'],z['old']):z for z in ev}
    assert len(em)==len(ev)
    cnt=Counter(); matched=defaultdict(list); recomputed=set()
    for i,(r,t,old,h) in enumerate(zip(src,generated,seq,prefix,strict=True),1):
        assert i==h['row']==old['row']==t['row'] and r['sample_id']==h['sample_id']==old['sample_id']==t['sample_id']
        text=r['messages'][1]['content'].split('### INTERACTION HISTORY')[1].split('### MEMORY QUERIES')[0]
        ids=re.findall(r'^\[(\d+)\]\s*$',text,re.M)
        dates=[dt.fromisoformat(x.strip()) for x in re.findall(r'^时间: (.*)$',text,re.M)]
        results=re.findall(r'^结果: (正确|错误)\s*$',text,re.M)
        assert len(ids)==len(dates)==len(results)==200
        b=ids[-1]; now=dates[-1]
        assert b==t['current']==h['current'] and now.isoformat()==t['cutoff']==h['cutoff']
        own=defaultdict(list)
        for n,(a,time,res) in enumerate(zip(ids[:-1],dates[:-1],results[:-1],strict=True),1):
            cnt['raw']+=1
            assert time<=now
            if time==now:cnt['tied']+=1;continue
            if a==b:cnt['repeat']+=1;continue
            own[a].append(dict(position=n,time=time.isoformat(),correct=res=='正确'))
        assert own==h['history']
        assert t['previous']==next(iter(old['positive']),None)
        choices=[];step=set();other=set()
        for a,events in own.items():
            k=a,b
            # Independent exhaustive check on this student's observed template labels only.
            if a in prof and (prof[a][0]==prof[b][0] or (prof[a][0],prof[b][0]) in rules):
                assert k in pg and 'structure' in pg[k]['routes']
                recomputed.add(k)
            if k not in pg:continue
            cnt['checked']+=1;matched[k].append(i)
            v=pg[k];e=em[i,a];typ=v['kind']
            assert e['events']==events and e['current']==b and e['kind']==typ
            assert v['previous']==orig.get(k,{}).get('kind','未入表')
            if items[a]['blocked'] or items[b]['blocked']:assert typ=='暂停'
            elif k not in recomputed:assert typ=='不选'
            elif prof[a][0]==prof[b][0]:assert typ=='同构' and prof[a][1]==prof[b][1]
            else:assert (typ,v['shared'],v['delta'])==rules[prof[a][0],prof[b][0]]
            if typ in ('同构','变式','步骤'):
                assert v['shared'] and v['delta'] and not re.search('[0-9]',v['shared']+v['delta'])
                if not all(z['correct'] for z in events):other.add(a)
                elif typ=='步骤':step.add(a)
                else:choices.append(a)
        choices.sort(key=int)
        choices.sort(key=lambda a:max(dt.fromisoformat(e['time']) for e in own[a]),reverse=True)
        choices.sort(key=lambda a:pg[a,b]['kind']=='变式')
        assert choices==t['eligible'] and t['selected']==next(iter(choices),None)
        assert set(t['steps'])==step and set(t['other_outcomes'])==other
        if choices:cnt['first']+=1
    assert cnt['checked']==len(ev) and matched=={k:t['rows'] for k,t in pg.items()}
    assert set(k for k,rs in retrieve_structure(prefix,prof,rules))==recomputed
    for i,a in [(11,'446'),(206,None),(219,'2422'),(263,'1121'),(406,'652')]:assert generated[i-1]['selected']==a
    assert all(pg[a,'1360']['kind']=='同构' for a in ['446','1114','1358','1983'])
    assert pg['1101','1120']['kind']=='不选'
    panel=read(BASE/'teacher420_20261219_r1/plan02/cases.jsonl')
    assert all(generated[x['row']-1]['previous']==x['new'] for x in panel)
    cnt['prior_panel_has_selection']=sum(bool(generated[x['row']-1]['selected']) for x in panel)
    # Synthetic fixtures only. Demonstrate domain-independent lookup, not OOD accuracy.
    local={'x':('链式求导','dy/dx=f′(g)g′','先辨识复合函数'),'y':('链式求导','dy/dx=f′(g)g′','先辨识复合函数'),
           'z':('相乘求导','d(uv)','按乘积法则'),'w':('链式求导','dy/dx=f′(g)g′','先辨识复合函数')}
    assert list(retrieve_structure([dict(current='x',history={'y':[],'z':[]},row=1)],local,{}))==[(('y','x'),1)]
    assert compare(local['y'],local['x'],{})[0]=='同构' and not compare(local['z'],local['x'],{}) and not compare(None,local['x'],{})
    assert not compare(local['x'],local['z'],{('相乘求导','链式求导'):('步骤','a','b')})
    save(dest/'checks.json',dict(cnt,run=d.name,api=0,updates=0,passed=True,paired=len(pg),checked_legacy=len(orig)))
    print(cnt)
if __name__=='__main__':
    d=OUT/sys.argv[1];dest=OUT/sys.argv[2];dest.mkdir();shutil.copy2(__file__,dest/'verify.py')
    try:verify(d,dest)
    except Exception as e:save(dest/'failed.json',dict(error=repr(e)));raise
