"""Recompute the held denominator and verify source, weights, labels and all 372 displays."""
from .audit import verify
from .paths import *
from .retrieve import hashfile
from lxml import html
def run(o):
    o.mkdir()
    b=o.parent
    for name in ['probe01','short01','drop01']:
        f,panel,m=verify(b,name)
        assert read(b/('audit_probe02' if name=='probe01' else 'audit_'+name)/'passed.json')['passed']
        assert digest(panel/'train.jsonl')==digest(b/'source01/people.jsonl')
        for file in ['pairs.json','lessons.json']:
            assert digest(panel/file)==digest(b/'probe01_in'/file)
    cfg=read(b/'drop01/result/generation_defaults.json')
    assert cfg['repetition_penalty']==1.05 and cfg['num_beams']==1
    old=rows(PRE/'phase01/result/steps.jsonl')
    logs=[]
    for stage,where in [('short01','weights01'),('drop01','weights02')]:
        folder=b/stage/'result';arm=read(b/(stage+'_in')/'manifest.json')['arms']
        raw=rows(folder/'steps.jsonl')
        n=1 if stage=='short01' else 2
        assert len(raw)==len(arm)*n
        ref=raw[:n]
        for a,c in zip(old[:n],ref,strict=True):
            for k in ['people','grad','labels','lr','loss','norm']:assert a[k]==c[k],k
        for j,t in enumerate(arm):
            tag='full' if t is None else 'omit'+str(t)
            receipt=read(folder/(tag+'_receipt.json'))
            assert hashfile(b/where/tag/'adapter_model.safetensors')==receipt['sha']
            assert digest(folder/(tag+'_receipt.json'))==digest(b/where/(tag+'_receipt.json'))
            assert receipt['exact']==(j==0)
            steps=raw[n*j:n*j+n]
            same=True;removed=0
            for k,(a,c) in enumerate(zip(ref,steps,strict=True)):
                assert c['tag']==tag and c['labels']==a['labels'] and c['people']==a['people']
                assert 0<c['lr']==1e-5 and c['norm']>1
                if same:assert a['per']==c['per']
                for i,g,h in zip(c['people'],c['grad'],a['grad'],strict=True):
                    if i==t:
                        assert max(g)==0;removed+=1
                    elif same:assert g==h
                if t in c['people']:same=False
            assert removed==int(t is not None)
            logs.append(dict(stage=stage,tag=tag,delta=receipt['delta'],effective=receipt['effective'],count=n,
              sha=receipt['sha'],errors=max(s['error'] for s in steps),shift=max(s['shift'] for s in steps),
              tokens=sum(s['tokens'] for s in steps),norms=[s['norm'] for s in steps]))
    assert len(logs)==len(set(r['sha'] for r in logs))==11
    for v in logs:add(o/'models.jsonl',v)
    group=rows(b/'impact02/labeled.jsonl')
    short=rows(b/'audit_short01/generated.jsonl')
    found={(r['name'],r['i']):r for r in group}
    assert len(found)==len(group)==340 and len(short)==32
    document=html.parse(str(b/'view02/逐人原稿.html'),parser=html.HTMLParser(encoding='utf8'))
    pages=document.xpath('//section')
    assert len(pages)==34
    for sec in pages:
        i=int(sec.get('id')[1:])
        shown=sec.xpath('.//article/pre/text()')
        assert Counter(shown)==Counter(v['text'] for v in group+short if v['i']==i)
    for p in rows(b/'impact02/pairs.jsonl'):
        i=p['i'];a=found['full',i];c=found['omit'+str(p['omit']),i]
        assert (a['key'],c['key'])==(p['full'],p['alt'])
        assert status(a)==p['before'] and status(c)==p['after']
    numbers=dict(weights=len(logs),steps=sum(v['count'] for v in logs),shift=max(v['shift'] for v in logs),
      norm_range=[min(min(r['norms']) for r in logs),max(max(r['norms']) for r in logs)],
      grad_error=max(v['errors'] for v in logs),reproduced=['short01/full','drop01/full'],replies=len(group+short),history_fail=sum(not r['first'] for r in group+short),
      limit=sum(r['limit'] for r in group+short),pairs=len(rows(b/'impact02/pairs.jsonl')),api=0)
    assert numbers['pairs']==272
    write(o/'summary.json',numbers);print(numbers)
    files=[f for d in ['probe01_in','short01_in','drop01_in','probe01/result','short01/result','drop01/result','impact02','view02','reach02','source01','paths01','blind01','spans03','fork01','penalty01a'] for f in (b/d).rglob('*') if f.is_file()]
    write(o/'hashes.json',{str(f.relative_to(b)):digest(f) for f in files})
if __name__=='__main__':run(Path(sys.argv[1]))
