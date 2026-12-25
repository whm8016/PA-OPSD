"""Reconcile independently annotated question structures with eligible personal history."""
import sys,csv,shutil
from datetime import datetime
from collections import defaultdict,Counter
from .retrieve import HOME,OUT,P,SOURCE,load,read,save,lines,sha

def records(name,n):
    for t in (HOME/(name+'.psv')).read_text(encoding='utf-8-sig').splitlines():
        if t.strip() and not t.startswith('#'):
            row=t.split('|')
            assert len(row)==n and all(row),row
            yield row

def schemas():
    prof={};rules={}
    for ids,name,form,step in records('patterns',4):
        for a in ids.split():
            assert a not in prof
            prof[a]=(name,form,step)
    names={e[0] for e in prof.values()}
    for src,dst,kind,shared,delta in records('transfer',5):
        for a in src.split():
            for b in dst.split():
                assert a!=b and a in names and b in names and (a,b) not in rules and kind in ('步骤','变式'),(a,b)
                rules[a,b]=(kind,shared,delta)
    return prof,rules

def compare(src,dst,rules):
    if not src or not dst:return None
    if src[0]==dst[0]:
        assert src[1:]==dst[1:]
        return ('同构',dst[2],'解法与所求角色一致。重新按本题给定的量、单位与位置代入。')
    return rules.get((src[0],dst[0]))

def retrieve_structure(hist,profiles,rules):
    index=defaultdict(set);incoming=defaultdict(set)
    for q,(name,_,_) in profiles.items():index[name].add(q)
    for a,b in rules:incoming[b].add(a)
    for x in hist:
        b=x['current']; target=profiles[b][0]
        for src in incoming[target]|{target}:
            for a in index[src].intersection(x['history']):
                yield (a,b),x['row']

def decide(a,b,it,profiles,rules):
    stop=[it[t]['warning'] or '原始资料有冲突' for t in (a,b) if it[t]['blocked']]
    if stop:return '暂停','',' / '.join(stop)
    v=compare(profiles.get(a),profiles[b],rules)
    if v:return v
    old=(profiles[a][2] if a in profiles else it[a]['step'] or it[a]['goal'])
    return '不选','',('旧题'+('涉及' if a in profiles else '原表记录为')+'「'+old+'」。' if old else '未确认旧题的关键条件。')+'本题需要「'+profiles[b][2]+'」。未核实可直接迁移的推理。'

def use(kind,events):
    outcomes={z['correct'] for z in events}
    if kind in ('不选','暂停'):return kind
    if len(outcomes)>1:return '对错并存'
    if True not in outcomes:return '仅有答错'
    return '仅步骤' if kind=='步骤' else '可选'

def rank(z):
    return (z['kind']!='同构',datetime.max-datetime.fromisoformat(z['last_time']),int(z['old']))

def csvout(path,headers,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers)
        for r in rows:
            assert len(r)==len(headers)
            w.writerow([("'"+s if isinstance(s,str) and s.startswith(('=','+','-','@')) else s) for s in r])
def main(d):
    snap=d/'source';snap.mkdir()
    for file in [*HOME.glob('*.py'),*HOME.glob('*.psv'),*HOME.glob('*.html')]:shutil.copy2(file,snap/file.name)
    src=OUT/'index01'; zdir=d/'teacher_only';zdir.mkdir()
    it,prev,seq=load();prof,rules=schemas()
    h=read(src/'prefix.jsonl')
    assert set(prof)<=set(it)
    hits={(x['old'],x['current']):x for x in read(src/'hits.jsonl')}
    orig=set(hits)
    added=defaultdict(set)
    for k,i in retrieve_structure(h,prof,rules):added[k].add(i)
    for (a,b),rows in added.items():
        rec=hits.setdefault((a,b),dict(old=a,current=b,why=[],rows=sorted(rows)))
        assert sorted(rows)==rec['rows']
        rec['why'].append('structure')
    assert prev.keys()<=hits.keys()
    pairs={}; byrow=defaultdict(list)
    for a,b in sorted(hits,key=lambda k:(int(k[1]),int(k[0]))):
        k=a,b; rec=hits[k]
        kind,shared,delta=decide(a,b,it,prof,rules)
        if kind in ('同构','变式','步骤'):assert k in added
        pa=prof.get(a,('未确认','',''));pb=prof[b]
        item=dict(old=a,current=b,previous=prev.get(k,{}).get('kind','未入表'),kind=kind,shared=shared,delta=delta,
                  old_type=pa[0],current_type=pb[0],old_form=pa[1],current_form=pb[1],rows=rec['rows'],routes=rec['why'])
        pairs[k]=item
        for i in rec['rows']:
            hist=h[i-1];events=hist['history'][a]
            assert b==hist['current'] and a!=b and all(t['time']<hist['cutoff'] for t in events)
            byrow[i].append(dict(row=i,old=a,current=b,kind=kind,use=use(kind,events),events=events,
                                 last_time=max(z['time'] for z in events)))
    out=[];evidence=[]
    for x,legacy in zip(h,seq,strict=True):
        i=x['row'];b=x['current']
        assert legacy['sample_id']==x['sample_id'] and i==legacy['row']
        cand=byrow[i];evidence.extend(cand)
        opts=sorted((z for z in cand if z['use']=='可选'),key=rank)
        ids=[v['old'] for v in opts];old=next(iter(legacy['positive']),None);new=next(iter(ids),None)
        why='同构优先，同类取最近一次答对' if new else '未找到经确认的同构或变式'
        if not new and any(z['kind'] in ('同构','变式') for z in cand):why='同构和变式只有错题或对错并存'
        elif not new and any(z['use']=='仅步骤' for z in cand):why='只核准了可迁移的局部步骤'
        if it[b]['blocked']:why='当前题资料冲突，暂停'
        change=('延续' if old==new else '更换') if new and old else ('补上' if new else '撤下' if old else '仍空')
        out.append(dict(row=i,sample_id=x['sample_id'],current=b,cutoff=x['cutoff'],previous=old,selected=new,change=change,
                        reason=why,eligible=ids,steps=[z['old'] for z in cand if z['use']=='仅步骤'],
                        other_outcomes=[z['old'] for z in cand if z['use'] in ('仅有答错','对错并存')]))
    lines(zdir/'pairs.jsonl',pairs.values());lines(zdir/'evidence.jsonl',evidence);lines(zdir/'train420.jsonl',out)
    ids={t for k in pairs for t in k}|{x['current'] for x in out}|set(prof)
    items={q:{k:it[q][k] for k in ('stem','options','images','warning','blocked')} for q in sorted(ids,key=int)}
    lines(zdir/'items.jsonl',(dict(q=q,**v,profile=prof.get(q)) for q,v in items.items()))
    def pairdata(ls):
        for z in ls:
            a=z['old'];b=z['current']
            yield [b,a,z['previous'],z['kind'],z['shared'],z['delta'],z['old_form'],z['current_form'],it[a]['stem'],it[b]['stem'],' '.join(map(str,z['rows']))]
    headers=['当前题','旧题','原判','复核','可迁移的推理','变化或不选原因','旧题结构','当前结构','旧题题干','当前题题干','涉及样本行号']
    csvout(d/'原591对逐对核查.csv',headers,pairdata(z for k,z in pairs.items() if k in prev))
    csvout(d/'补查候选.csv',headers,pairdata(z for k,z in pairs.items() if k not in prev))
    def rows():
        for x in out:
            a=x['selected'];b=x['current'];o=x['previous'];z=pairs.get((a,b),{})
            yield [x['row'],b,o,pairs[o,b]['kind'] if o else '',a,z.get('kind'),x['change'],z.get('shared'),z.get('delta',x['reason']),
                   ' '.join(x['eligible']),' '.join(x['steps']),' '.join(x['other_outcomes']),it[b]['stem'],it[o]['stem'] if o else '',it[a]['stem'] if a else '']
    csvout(d/'420条匹配前后.csv',['样本行','当前题','原首选','原首选复核','新首选','新关系','变化','可迁移的推理','差别或留空原因','全部可选含首选','仅步骤且答对','仅错或对错并存','当前题题干','原首选题干','新首选题干'],rows())
    from .page import render
    render(d,out,items,pairs,byrow)
    stats=dict(original=Counter(pairs[k]['kind'] for k in prev),
               local=Counter(pairs[k]['kind'] for k,v in prev.items() if v['kind']=='局部步骤'),
               cluster=Counter(pairs[k]['kind'] for k,v in prev.items() if v['kind']=='同簇复现'),
               extra=Counter(v['kind'] for k,v in pairs.items() if k not in prev),
               cases=Counter(z['change'] for z in out),selected=Counter(pairs[z['selected'],z['current']]['kind'] for z in out if z['selected']),
               selected_new=sum(bool(z['selected']) and (z['selected'],z['current']) not in prev for z in out),
               use=Counter(z['use'] for z in evidence),all_pairs=len(pairs),index_extra=len(set(hits)-orig),profiles=len(prof),events=len(evidence),
               inputs={str(t):sha(t) for t in [SOURCE,*sorted(P.glob('*.jsonl')),src/'prefix.jsonl',src/'hits.jsonl']},
               files={str(t.relative_to(d)):sha(t) for t in d.rglob('*') if t.is_file()},api=0,updates=0)
    save(d/'status.json',stats)
    print({k:v for k,v in stats.items() if k not in ('files','inputs')})
if __name__=='__main__':
    d=OUT/sys.argv[1];d.mkdir()
    try:main(d)
    except Exception as e:save(d/'failed.json',dict(error=repr(e)));raise
