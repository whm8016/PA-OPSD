"""Final local verification of training-only papers, receipts, new API requests and authorizations."""
import sys,math
from . import R,SRC,PRIOR,O,DK,P,BASE,read,rows,sha,dump,lines,hidden
from .score import CFG,engine,ROOT,C,CAP,RETRY
def verify(dest):
    from collections import Counter
    data=[];groups={};ready=[];common=None;marks=[]
    frozen=read(R/'plan.json')
    assert frozen['base']==BASE and frozen['sealed']==False
    from ..tutor_loss20.panel import dry
    from ..dk_teacher128 import card,header,qid
    ids=dry()
    timechecks={}
    for name in ('fit','dev'):
        items=rows(P/(name+'.jsonl'))
        assert [x['id'] for x in items]==frozen[name]==ids[name+'_ids']
        total=0
        for x in items:
            now=header(x).rsplit('时间: ',1)[1].splitlines()[0]
            for rec in card(x)['可引用历史']:
                assert rec.splitlines()[0]!='['+qid(x)+']' and rec.rsplit('时间: ',1)[1].splitlines()[0]<now
                total+=1
        timechecks[name]=dict(n=len(items),questions=len(set(map(qid,items))),history=total)
    for j in sorted(R.glob('*_fit[0-9][0-9]')):
        if not (j/'verified.json').is_file():continue
        v=read(j/'verified.json');k=v['key'];p=j/'payload';r=j/'result'
        assert k not in groups and v['fit']==128 and v['n']==140 and v['steps']==32
        assert sha(p/'bind.json')==v['bind'] and sha(r/'responses.jsonl')==v['sha']
        cfg=read(p/'bind.json')
        assert all(sha(p/f)==h for f,h in cfg['sha'].items())
        receipt=read(j/'returned.json')
        assert receipt['exit']==0 and receipt['archive']==sha(j/'return.tar')
        assert all(sha(j/f)==h for f,h in receipt['files'].items())
        tech=R/j.name.replace('_fit','_smoke')
        assert read(tech/'payload/bind.json')==dict(cfg,smoke=True)
        assert read(tech/'verified.json')['fit']==4 and read(tech/'verified.json')['steps']==1
        assert v['student']==sha(r/'adapter/adapter_model.safetensors') and v['student']!=BASE
        assert sha(p/'dev.jsonl')==sha(P/'dev.jsonl')
        assert v['unmodified_teacher']==BASE and v['grad_min']>0 and v['min_change']>0
        diag=v['diagnosis_fixed_offline']
        if common is None:common=diag
        assert common==diag and common['correct']==111 and diag['n']==140
        drafts=rows(r/'rollouts.jsonl');targets=rows(p/'fit.jsonl')
        assert [z['id'] for z in targets]==[z['id'] for z in drafts]==frozen['fit']
        assert [z['id'] for z in rows(r/'responses.jsonl')]==frozen['dev']
        assert [v['prompt'] for v in rows(r/'responses.jsonl')]==[v['prompt'] for v in rows(PRIOR/'b1_fit01/result/responses.jsonl')]
        s=rows(r/'steps.jsonl')
        assert len(s)==32 and all(t['base_equal'] and t['updated'] and t['grad']>0 and t['logit_delta']>0 for t in s)
        if (r/'supervision.jsonl').exists():
            sup=rows(r/'supervision.jsonl')
            assert all(t['lr']==5e-5 and t['step']==i+1 and t['seed']==42+4*i for i,t in enumerate(sup))
        else:sup=s
        assert len(sup)==32 and all(t['student_change']>0 and t['teacher_gradients']==0 for t in sup)
        model=read(r/'done.json')
        norms=model['norms']
        assert len(norms)==196 and all(t['frobenius']>0 for t in norms.values())
        numbers=dict(key=k,stage=j.name,card=read(j/'device.json')['port'],steps=len(s),fit=len(targets),dev=v['n'],
          snapshot=v['unmodified_teacher'],student=v['student'],update=math.sqrt(sum(z['frobenius']**2 for z in norms.values())),
          grad_min=v['grad_min'],grad_max=max(t['grad'] for t in s),student_min=v['min_change'],teacher_grads=0,
          empty=v['empty'],seconds=model['seconds'],hash=sha(j/'verified.json'),extra=v['extra'])
        responses=rows(r/'responses.jsonl')
        openings=Counter(x['content'].strip().splitlines()[0] if x['content'].strip() else '' for x in responses)
        numbers.update(top_opening=list(openings.most_common(1)[0]),unique_openings=len(openings))
        numbers.update(mean_tokens=sum(len(a['tokens']) for a in responses)/140,
                       truncated=sum(len(a['tokens'])==192 and a['tokens'][-1] not in (151643,151645) for a in responses))
        if k in ('scope','uniform'):
            numbers.update(online=sum(len(seq) for x in drafts for seq in x['group']),ce=sum(len(seq) for x in drafts for seq,pos in zip(x['group'],x['positive']) if pos))
            assert rows(tech/'result/rollouts.jsonl')==drafts[:4]
            assert rows(tech/'result/calibration.jsonl')==rows(r/'calibration.jsonl')[:4]
        else:
            numbers.update(ce=sum(sum(x['keep']) for x in drafts),online=sum(len(x.get('kl_gradient',[])) for x in drafts))
            if k in ('sdpo','critic','rewrite_control'):
                fb=rows(r/'feedback.jsonl');assert len(fb)==128
                numbers.update(feedback=dict(Counter(x['errors'][0]['source'] for x in fb if x['route']!='baseline')),
                  masked=sum(x['cut'] for x in fb))
                for i,(x,z) in enumerate(zip(fb,drafts)):
                    if x['cut']:assert not any(z['kl_gradient'][:x['cut']])
                    if x['route']!='baseline':
                        marks.append(dict(group=k,i=i,id=x['id'],reason=x['errors'][0]['source'],evidence=x['errors'][0]['quote'],note=x['note']))
        groups[k]=numbers
    if 'scope' in groups and 'uniform' in groups:
        a,b=[R/groups[k]['stage']/'result' for k in ('scope','uniform')]
        assert rows(a/'calibration.jsonl')==rows(b/'calibration.jsonl')
        x,y=[rows(d/'rollouts.jsonl')[:4] for d in (a,b)]
        for i,j in zip(x,y,strict=True):
            assert all(i[t]==j[t] for t in ('id','teacher','prompt','group','logit_ab','positive','student_nll','teacher_nll'))
        assert any(i['weight']!=j['weight'] for i,j in zip(x,y))
    if 'jointdk' in groups and 'demo' in groups:
        x,y=[rows(R/groups[k]['stage']/'result/rollouts.jsonl') for k in ('jointdk','demo')]
        assert all(a['gold']==b['tokens'] and a['prompt']==b['prompt'] and a['keep']==b['keep'] for a,b in zip(x,y,strict=True))
    if 'optional' in groups:
        x,y=[rows(R/groups[k]['stage']/'result/rollouts.jsonl') for k in ('jointdk','optional')]
        assert sum(a['teacher']!=b['teacher'] for a,b in zip(x,y,strict=True))==127
        assert all(all(a[t]==b[t] for t in ('gold','prompt','keep')) for a,b in zip(x,y,strict=True))
        assert [a['tokens'] for a in x[:4]]==[a['tokens'] for a in y[:4]]
    expert=O/'expert21_20261220_r1'/'calls01'
    assert len(list(expert.glob('*.claim')))==128
    count,extra=engine.budget(C)
    assert count<=CAP and extra<=RETRY and count+128<=1600
    use=[read(p)['usage'] for p in C.glob('*.json')]
    usage={k:sum(x[k] for x in use) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    assert all(read(p)['model']==CFG['model'] for p in C.glob('*.claim'))
    dest.mkdir()
    lines(dest/'feedback.jsonl',marks)
    dump(dest/'verified.json',dict(groups=groups,completed=len(groups),diagnosis=common,calls=count,extra=extra,content=usage,
          expert=128,total=count+128,api=CFG,timechecks=timechecks,feedback=sha(dest/'feedback.jsonl')))
    print(list(groups),count,extra)
if __name__=='__main__':
    hidden();verify(R/sys.argv[1])
