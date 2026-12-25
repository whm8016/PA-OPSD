"""Trace CE, online KL, deployment prompts and the observed training signal for all arms."""
from . import *
from .plan import verify,DATA,AUD,SPECS
import sys,re
from collections import Counter
from statistics import mean

def review(name):
    dest=R/name;dest.mkdir()
    plan=verify();ptr=R/'full_check01/verified.json';full=read(ptr)
    weights=R/'weights_full01/verified.json';qr=read(weights)
    assert qr['proof']==sha(ptr)
    manual=read(AUD/'verified.json');idx=set(manual['accepted']);act=rows(AUD/'audit.jsonl')
    assert len(idx)==29
    info=rows(DATA/'ledger.jsonl')
    bracket=re.compile(r'[\[【]\s*(\d+)\s*[\]】]|第\s*\d+\s*题')
    pref=[]
    for i in sorted(idx):
        f=act[i]['correction']; ids=bracket.findall(f['pre'])
        x=rows(DATA/'fit.jsonl')[i]
        assert set(ids)<={h.splitlines()[0].strip('[]') for h in card(x)['可引用历史']}
        pref.append(dict(i=i,qid=act[i]['qid'],prefix=len(f['prefix']),ids=ids,first=info[i]['first_tokens']))
    lines(dest/'prefix.jsonl',pref)
    revised='revision' in plan
    masked=589 if revised else 629
    numbered=[23,44,57,124] if revised else [23,44,57,77,124]
    assert len(pref)==len(idx) and sum(x['prefix'] for x in pref)==masked
    assert [r['i'] for r in pref if r['ids']]==numbered
    assert not any(bracket.search(x['text']+x['first']) for x in info)
    dev=rows(DATA/'dev.jsonl')
    assert all(set(x)=={'id','prediction','public'} for x in dev)
    prot={k:prompt(x['public']) for k,x in enumerate(dev)}
    traces={};sample={};table={}
    for arm in SPECS:
        mode,online,extra=SPECS[arm];f=R/full['runs'][arm]
        assert sha(f/'verified.json')==full['artifacts'][arm]
        v=read(f/'verified.json');g=f/'result'
        assert all(sha(g/n)==h for n,h in v['artifacts'].items())
        outputs=rows(g/'responses.jsonl')
        for j,(out,x) in enumerate(zip(outputs,dev,strict=True)):
            assert out['prompt']==prot[j] and out['id']==x['id'] and out['prediction']==x['prediction'] and out['raw']==(arm=='raw')
        base=dict(n=140,empty=v['empty'],truncated=v['truncated'],past192=v['past192'],
                  length=mean(len(x['tokens']) for x in outputs),seconds=v['seconds'],start=v['init'],end=v['final'])
        table[arm]=base
        if not v['steps']:
            assert arm in ('b0','raw') and v['init']==v['final'];continue
        assert v['final']==qr['fingerprint'][arm] and v['teacher_unchanged'] and v['reloaded']
        batch=rows(g/'steps.jsonl');ls=rows(g/'rollouts.jsonl')
        assert len(batch)==32 and len(ls)==128
        traces[arm]=ls
        sample[arm]=dict(ce_active=0,ce_masked=0,ce_zeros=0,kl=0,kl_zeros=0,ce_eos=0,kl_eos=0,
            corrections=0,feedback=0,mask_id_rows=0)
        ctr=Counter()
        for i,r in enumerate(ls):
            assert r['i']==i and r['id']==plan['fit'][i]
            first=(mode=='first' and i in idx)
            p=len(r['keep'])-sum(r['keep']);mask=r['keep']
            if first:
                assert p==len(act[i]['correction']['prefix']) and r['gold'][:p]==act[i]['correction']['prefix']
            else:assert not p
            segment=engine().decode(r['gold'][p:],skip_special_tokens=True)
            assert segment==info[i]['first' if first else 'text']
            assert all(v==0 for v in r['ce_gradient'][:p])
            assert len(r['ce_gradient'])==len(mask) and r['ce_weight']==(.5 if online else 1)
            assert r['kl_weight']==(.5 if online else 0)
            ctr['corrections']+=int(first);ctr['feedback']+=r['extra']
            ctr['ce_active']+=sum(mask);ctr['ce_masked']+=p
            ctr['ce_zeros']+=sum(v==0. for v in r['ce_gradient'][p:])
            ctr['ce_eos']+=r['gold'][-1]==EOS
            ctr['mask_id_rows']+=int(first and bool(bracket.search(act[i]['correction']['pre'])))
            if online:
                assert r['kl_range']==[0,len(r['tokens'])]
                ctr['kl']+=len(r['tokens'])
                ctr['kl_zeros']+=sum(v==0. for v in r['kl_gradient'])
                ctr['kl_eos']+=r['tokens'][-1] in (151645,151643)
        sample[arm].update(ctr)
        assert ctr['ce_active']==v['ce_tokens'] and ctr['kl']==v['kl_tokens']
        assert ctr['ce_eos']==128-ctr['corrections']
        assert ctr['ce_masked']==(masked if mode=='first' else 0)
        assert ctr['mask_id_rows']==(len(numbered) if mode=='first' else 0)
        assert ctr['feedback']==(29 if extra else 0)
        base.update(steps=len(batch),gradient_min=min(x['grad'] for x in batch),gradient_max=max(x['grad'] for x in batch),
               ce_error=v['ce_err'],kl_error=v['kl_err'],cpu_check=qr['delta'][arm],measured=sample[arm])
    def equal(*arms,field):
        rows_=[traces[k] for k in arms]
        return [i for i in range(128) if all(k[i][field]==rows_[0][i][field] for k in rows_[1:])]
    first_case=min(idx)
    assert first_case==10
    assert equal('b2','b5',field='gold')==equal('b3','b4','b6',field='keep')==list(range(128))
    assert set(equal('b2','b4',field='gold'))==set(range(128))-idx
    assert set(equal('b2','b5',field='teacher'))==set(range(128))-idx
    initial=equal('b2','b4','b5','b6',field='tokens')
    assert initial[:12]==list(range(12))
    for i in range(12):
        assert traces['b2'][i]['kl']==traces['b4'][i]['kl'] and traces['b5'][i]['kl']==traces['b6'][i]['kl']
        assert (traces['b2'][i]['teacher']!=traces['b5'][i]['teacher'])==(i in idx)
    # The first two affected rows are in the same third batch, prior to its update.
    assert sorted(idx)[:2]==[10,11]
    rows_=[]
    for i in (10,11,71):
        for a,ls in traces.items():
            t=ls[i]
            rows_.append(dict(i=i,arm=a,ce=t['ce'],kl=t['kl'],loss=t['loss'],p=len(t['prompt']),
                teacher=len(t['teacher'] or []),active=sum(t['keep']),masked=len(t['keep'])-sum(t['keep']),
                online=len(t['tokens'] or []),feedback=t['extra'],ce_err=t['ce_error'],kl_err=t['kl_error']))
    lines(dest/'cases.jsonl',rows_)
    dump(dest/'verified.json',dict(plan=sha(R/'plan.json'),check=sha(ptr),weights=sha(weights),api=0,
        groups=table,same_online=initial,
        source=sha(__file__),files={f.name:sha(f) for f in dest.iterdir()}))
    print('covered',len(table),'prefix ID counts',[(k,v['mask_id_rows']) for k,v in sample.items()])
if __name__=='__main__':review(sys.argv[1])
