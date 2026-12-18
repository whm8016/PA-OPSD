"""Offline reconciliation, keeps a failed reproduction visible instead of drawing causal conclusions."""
from .source import *
import math
def verify(root,stage):
    run=root/stage;src=root/(stage+'_in')
    returned=read(run/'returned.json')
    assert returned['rc']=='0' and digest(run/'return.tar')==returned['sha']
    f=run/'result';m=read(src/'manifest.json')
    assert m['stage']==stage
    for folder,file,field in [(f,'done.json','hashes'),(src,'manifest.json','files')]:
        for path,h in read(folder/file)[field].items():assert digest(folder/path)==h
    setup=read(f/'setup.json');cfg=read(f/'config.json')
    assert setup['loss']==digest(run/'loss.py')
    assert setup['entry']==digest(run/'worker.py') and setup['learn']==digest(Path(__file__).parent.parent/'tutor_transfer/learn.py')
    assert cfg['input']==digest(src/'manifest.json') and cfg['code'][0]==digest(run/'engine.py')==digest(PRE/'phase01/engine.py')
    assert cfg['parent']==m['parent'] and cfg['plan']==digest(root/'干预方案.md') and cfg['lr']==m['lr']
    assert cfg['prefix']==0 and cfg['generation_batch']==16 and cfg['seed']==1216
    return f,src,m

def run(out,stage):
    out.mkdir()
    root=out.parent
    f,src,m=verify(root,stage)
    tok=Tokenizer.from_file(str(TOK))
    train=rows(src/'train.jsonl')
    assert train==rows(root/'source01/people.jsonl') and len(train)==34
    batches=read(src/'lessons.json')
    pairs=read(src/'pairs.json')
    olds={(r['i'],r['arm']):r for r in rows(root/'source01/raw.jsonl')}
    report={}
    def deploy(name,expected,compare):
        rr=rows(f/(name+'.jsonl'))
        diff=[]
        for t,r in zip(expected,rr,strict=True):
            assert t['id']==r['id'] and t['prompt']==r['prompt'] and t['prediction']==r['prediction']
            assert len(r['tokens'])<=192 and tok.decode(r['tokens'])==r['content']
            if compare and r['tokens']!=olds[t['i'],compare]['tokens']:diff.append(t['i'])
            add(out/'generated.jsonl',dict(i=t['i'],name=name,text=r['content'],first=truth(t,r['content']),limit=len(r['tokens'])==192))
        return diff
    if m['mode']=='probe':
        assert not (f/'steps.jsonl').exists() and m['lr']==0
        forced=rows(f/'forced.jsonl')
        forks=rows(f/'forks.jsonl')
        assert len(forced)==96 and len(forks)==80
        assert len({(r['model'],r['batch'],r['i']) for r in forced})==96
        lookup={(v['model'],v['batch'],v['i']):v for v in forced}
        for name in m['snapshots']:
            group=[v for v in forks if v['model']==name]
            for r,x in zip(group,pairs,strict=True):
                assert (r['i'],r['win'],r['lose'])==(x['i'],x['win'],x['lose'])
            for j,g in enumerate(batches):
                for x in g:
                    v=lookup[name,j,x['i']]
                    assert x['step']==v['target'] and x['previous']==v['previous']
                    assert all(len(v[k])==len(x['step']) for k in ['loss','rank','argmax','best_gap'])
                    assert all(math.isfinite(z) and z>=0 for z in v['loss']) and v['shift']<2.5
        change=[]
        for j,g in enumerate(batches):
            for x in g:
                before,after=[lookup['parent' if k==0 else HIST[k],j,x['i']] for k in (j//2,j//2+1)]
                avg=lambda v:sum(v)/len(v)
                results=dict(i=x['i'],batch=j,easier=avg(after['loss'])<avg(before['loss']),
                    first=after['loss'][0]<before['loss'][0],top=after['argmax'][0]==x['step'][0],
                    outranks_prior=after['margin']>0,gap_before=before['best_gap'][0],gap_after=after['best_gap'][0],
                    mean_before=avg(before['loss']),mean_after=avg(after['loss']),rank_before=before['rank'][0],rank_after=after['rank'][0])
                change.append(results);add(out/'diff.jsonl',results)
        report['changed_by_batch']=deploy('parent',train,'capture02')
        report['target_counts']={k:sum(v[k] for v in change) for k in ('easier','first','top','outranks_prior')}
        report['max_shift']=max(v['shift'] for v in forced)
    else:
        steps=rows(f/'steps.jsonl')
        short=m['mode']=='short'
        count=1 if short else 2
        assert len(steps)==count*len(m['arms'])
        assert m['arms']==([None,149] if short else [None]+[x['i'] for x in sum(batches[:2],[])])
        for omit in m['arms']:
            name='full' if omit is None else 'omit'+str(omit)
            receipt=read(f/(name+'_receipt.json'))
            assert receipt['count']==count and receipt['delta']>0 and receipt['effective']>0 and receipt['frozen']
            gs=[s for s in steps if s['tag']==name]
            for xs,s in zip(batches[:count],gs,strict=True):
                assert s['people']==[x['i'] for x in xs] and s['active']==[int(x['i']!=omit) for x in xs]
                assert s['norm']>0 and s['error']<2e-6 and s['shift']<2.5 and s['lr']==1e-5
                assert abs(s['loss']-sum(a*v for a,v in zip(s['active'],s['per']))/4)<1e-5
                assert s['tokens']==sum(len(x['step']) for x in xs if x['i']!=omit)
                for x,y,g in zip(xs,s['labels'],s['grad'],strict=True):
                    assert [v for v in y if v!=-100]==x['step'] and len(y)==len(g)
                    assert all(u==0 for u,v in zip(g,y) if v==-100)
                    assert (max(g)>0)==(x['i']!=omit)
            compare='phase01' if not short and not omit else None
            diff=deploy(name,train[:16] if short else train,compare)
            report[name]=dict(delta=receipt['delta'],sha=receipt['sha'],mismatch=diff,err=max(v['error'] for v in gs))
        expected=m['one'] if short else m['snapshots']['phase01']
        # A different serializer may change file bytes. Stop and compare tensors before accepting.
        write(out/'checks.json',report)
        assert report['full']['sha']==expected and not report['full']['mismatch']
    write(out/'passed.json',dict(passed=True,stage=stage,entry=digest(__file__),details=report))
    print(report)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
