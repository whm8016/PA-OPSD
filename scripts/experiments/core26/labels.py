"""Blind revision reader. Match only byte-identical responses for the same learner and public context."""
from . import R,read,rows,dump,lines,sha,hidden
from .prior import FIRST,SECOND
from .plan import verify,DATA
from .readout import material,normalize,date,legal
from .math_check import rubric
from .rating import parse,mark
from .figures import parse as parse_fig
import re,sys,hashlib,collections

def old():
    d=FIRST/'blind01'
    a=FIRST/'ratings01/verified.json';b=FIRST/'figure_rates01/verified.json'
    assert sha(a)=='5e3d80d70706051f53445afa769146cba30bcb6d17ee90f53aed66769483dae8'
    assert sha(b)=='f71ea65ea7a2b35ff4de56c1037000cb5bd5276601e2baa8f88b872c1b04b2e0'
    v=read(a);fig=read(b)
    assert v['blinded']==sha(d/'binding.json') and v['marks']==sha(d/'marks.json')
    assert read(d/'binding.json')['files']['masked.jsonl']==sha(d/'masked.jsonl')
    assert all(sha(d/name)==key for files in (read(d/'marks.json'),fig['marks']) for name,key in files.items())
    assert sha(FIRST/'data02/dev.jsonl')==sha(DATA/'dev.jsonl')
    for n in ['判读约定.md','原题补核约定.md','math01/verified.json','figures01/verified.json']:
        assert sha(FIRST/n)==sha(R/n)
    items=rows(d/'masked.jsonl')
    result=parse(d,items,True)
    img=parse_fig(d,items,True)
    src={}
    for p in sorted(d.glob('picture*.tsv')):
        for l in p.read_text('utf8').splitlines():
            i,c,n=l.split('\t');src[int(i)]=c.split()
    return items,result,src

def match(old_items,verdicts,image,items):
    keep=[];todo=[]
    for a,b in zip(old_items,items,strict=True):
        assert all(a[k]==b[k] for k in ('i','q','image','old','current'))
        i=b['i'];labels,note=verdicts[i]
        assert len(set(a['answers']))==len(a['answers'])
        for j,t in enumerate(b['answers']):
            row=dict(i=i,pos=j,letter=chr(97+j),hash=hashlib.sha256(t.encode('utf8')).hexdigest())
            if t not in a['answers']:
                todo.append(row);continue
            h=a['answers'].index(t)
            code=labels[h]
            fig=image[i][h] if b['image'] else None
            direct=fig if fig else code
            quote=''
            if direct.startswith('M') or 'G' in direct:
                quote=re.search(chr(97+h)+'「([^」]+)」',note)[1]
            keep.append(dict(**row,previous=h,reference=chr(97+h),earlier_note=note,code=code,image=fig,quote=quote))
    return keep,todo
def prepare(blind,tag):
    hidden();p=verify()
    assert R==SECOND and 'revision' in p
    d,m=material(blind)
    assert read(d/'binding.json')['seed']!=read(FIRST/'blind01/binding.json')['seed']
    keep,todo=match(*old(),m)
    assert len(keep)>=140 and len(keep)+len(todo)==read(d/'binding.json')['unique']
    folder=R/tag;folder.mkdir()
    lines(folder/'same.jsonl',keep);lines(folder/'new.jsonl',todo)
    s=dict(n=140,slots=1120,matched=len(keep),new=len(todo),learners_with_new=len({x['i'] for x in todo}),
           unique=len(keep)+len(todo),separate_image=sum(m[t['i']-1]['image'] for t in todo),
           plan=sha(R/'plan.json'),blind=sha(d/'binding.json'),tag=blind,api=0,
           prior=sha(FIRST/'blind01/binding.json'),source=sha(__file__),
           files={f.name:sha(f) for f in folder.iterdir()})
    dump(folder/'verified.json',s);print(s)

def packet(name):
    folder=R/name
    s=read(folder/'verified.json')
    d,m=material(s['tag'])
    assert sha(d/'binding.json')==s['blind'] and sha(R/'plan.json')==s['plan']
    assert all(sha(folder/k)==v for k,v in s['files'].items())
    old=collections.defaultdict(dict)
    need=collections.defaultdict(list)
    for t in rows(folder/'same.jsonl'):old[t['i']][t['pos']]=t
    for t in rows(folder/'new.jsonl'):need[t['i']].append(t['pos'])
    for x in m:
        i=x['i']
        assert sorted(list(old[i])+need[i])==list(range(len(x['answers'])))
    return d,m,old,need

def show(tag,a,b):
    d,m,_,need=packet(tag);rules=rubric()
    pictures={x['q']:x for x in rows(R/'figures01/by_question.jsonl')}
    for x in m[int(a)-1:int(b)]:
        i=x['i'];q=x['q']
        print(i,'图' if x['image'] else '文',q,normalize(x['current'].split('知识点:')[0].split(']\n',1)[1]))
        ref=rules.get(q) or pictures[q]
        print('核',ref['answer'],ref['relation'],ref.get('trap',''))
        for h in sorted(x['old'],key=date):
            print(h.splitlines()[0],h[-1],normalize(h.split('知识点:')[0].split(']\n',1)[1]))
        for h in x['outside']['recovered']:
            print('卡外旧',h.splitlines()[0],h[-1],normalize(h.split('知识点:')[0].split(']\n',1)[1]))
        for k in ('tied','never'):
            if x['outside'][k]:print(k,x['outside'][k])
        for j in need[i]:print(chr(j+97),normalize(x['answers'][j]) or '空答')
        if not need[i]:print('均相同')

def compose(x,prev,choices,notes):
    i=x['i']
    assert sorted(list(prev)+list(choices))==list(range(len(x['answers']))),(i,prev.keys(),choices.keys())
    codes=[];fig=[];tags=[]
    assert notes and '\n' not in notes and '\t' not in notes
    for j,s in enumerate(x['answers']):
        letter=chr(97+j)
        if j in prev:
            t=prev[j];base=t['code'];pic=t['image']
            assert hashlib.sha256(s.encode('utf8')).hexdigest()==t['hash']
            tags.append('%s←%s'%(letter,t['reference'])+('' if not t['quote'] else ' '+letter+'「'+t['quote']+'」'))
            assert not re.search(letter+'「',notes),(i,letter,'annotation refers to a reused quote')
        else:
            raw=choices[j];v,kind=mark(raw)
            assert v[0] in 'PMUW' and len(set(v[1:]))==len(v[1:]) and set(v[1:])<=set('DHOKBLG'),(i,j,raw)
            assert not (v[0]=='W' and 'D' in v),(i,j,'W and D')
            if x['image']:
                base='I'+v[1:].replace('G','')
                pic=raw[:2 if kind else 1]+('G' if 'G' in v else '')
            else:
                assert 'G' not in v
                base=raw;pic=None
            if kind or 'G' in v:
                m=re.search(letter+'「([^」]+)」',notes)
                compact=lambda z:re.sub(r'\s+','',normalize(z))
                assert m and compact(m[1]) and compact(m[1]) in compact(s),(i,letter,'quote',m and m[1],s)
        b,_=mark(base)
        legal(b,x['image'])
        assert bool(pic)==x['image']
        codes.append(base)
        if pic:fig.append(pic)
    note=notes+('  相同回复沿用前轮同人判读，详见 same.jsonl。'+'，'.join(tags) if tags else '')
    return (str(i)+'\t'+' '.join(codes)+'\t'+note,str(i)+'\t'+' '.join(fig)+'\t'+note if fig else '')

def record(tag,entry):
    d,items,prev,need=packet(tag)
    assert not (d/'marks.json').exists() and not (R/'consistency01/verified.json').exists()
    old=set(parse(d,items,False))
    a=[];b=[];batch=[]
    for line in entry.strip().splitlines():
        if not line.strip():continue
        i,t,note=line.split('|',2)
        i=int(i);x=items[i-1]
        assert i==x['i'] and i not in old|set(batch)
        batch.append(i)
        codes={} if t=='-' else {ord(v[0])-97:v[1:] for v in t.split()}
        assert list(codes)==need[i] and (not codes or len(t.split())==len(codes)),(i,need[i],t)
        k,j=compose(x,prev[i],codes,note)
        a.append(k)
        if j:b.append(j)
    assert batch and batch==list(range(batch[0],batch[-1]+1))
    paths=[(d/(k+f'{batch[0]:03d}.tsv'),v) for k,v in [('part',a),('picture',b)] if v]
    assert not any(p.exists() for p,v in paths)
    for p,v in paths:
        with p.open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(v)+'\n')
    completed=parse(d,items,False);pics=parse_fig(d,items)
    assert len(completed)==len(old)+len(batch) and len(pics)==sum(items[k-1]['image'] for k in completed)
    print('checked',len(completed),'of 140, new replies',sum(len(need[k]) for k in completed))

if __name__=='__main__':
    {'prepare':prepare,'show':show}[sys.argv[1]](*sys.argv[2:])
