"""Fit joint pair gate, verify public runtime, and fail closed on mismatched SFT targets."""
import sys,traceback,shutil
from contextlib import redirect_stdout
from collections import Counter
from threadpoolctl import threadpool_limits
import joblib
from .exact_fit import HERE,V2,stats,SOURCE,Path,rows,read,lines,sha,dump,B
from .exact_forest import classifier,candidates,display
from .exact_nested import setrow
from .exact_router import decide,Harness
from .live_gpu import ROOT
from .live import fields

def run(out,f,n):
    pool=SOURCE/'pool01/features.joblib'
    raw=ROOT/'pool01/public.jsonl'
    actual=ROOT/'pack02/retain/sft420.jsonl'
    code={x.name:sha(x) for x in Path(__file__).parent.glob('exact_*.py') if x.name!='exact_original.py'}
    dump(out/'config.json',dict(api=0,gpu=0,code=code,
        inputs={str(p):sha(p) for p in [pool,V2,raw,actual,n/'summary.json',n/'direct.jsonl',f/'frozen.json',f/'ids.json']}))
    assert sha(pool)==read(SOURCE/'pool01/status.json')['pool']
    for k,v in read(f/'frozen.json').items():assert sha(f/k)==v
    assert read(n/'status.json')['ok'] and read(f/'status.json')['ok']
    data=joblib.load(pool)
    ids=read(f/'ids.json'); dump(out/'ids.json',ids)
    assert ids==read(n/'manifest.json')
    assert [r['id'] for r in data]==ids['train']+ids['dev']
    gold0={r['id']:{a['record'] for a in r['selected']} for r in rows(V2)}
    gold=[gold0[r['id']] for r in data[:420]]
    def actual_set(i,p):return {data[i]['h'][z-1] for z in p}
    def encode(i,ps):return sum(1<<j for j,p in enumerate(ps) if data[i]['h'][p-1] in gold[i])
    design=[setrow(r) for r in data]
    mask=[encode(i,ps) for i,(ps,x) in enumerate(design[:420])]
    assert all(int(y).bit_count()==len(g) for y,g in zip(mask,gold))
    m=classifier().fit([v for _,v in design[:420]],mask)
    folder=out/'bundle'
    folder.mkdir()
    joblib.dump(m,folder/'set.joblib',compress=2)
    shutil.copytree(f/'bundle',folder/'membership')
    sc=rows(f/'revised_train_oof_scores.jsonl')
    tr=rows(f/'revised_train_oof.jsonl')
    # Inner validation never sees the held student's citation labels.
    inner={(a['outer'],a['i']):a['score'] for a in read(n/'inner_scores.json')}
    allcuts=(.5,.4,.3,.2,.1,0.)
    def tune(ix,lookup):
        def metric(c):
            right=[]
            for i in ix:
                s=lookup(i)
                p=decide(sc[i]['positions'],s,c,[],0)
                if actual_set(i,p)==gold[i]:right.append(i)
            return len(right),sum(bool(gold[i]) for i in right)
        return max(allcuts,key=metric)
    first=tune(range(420),lambda i:sc[i]['scores'])
    dump(folder/'router.json',dict(first=first,code=code,assets={k:sha(folder/k) for k in ('membership/manifest.json','set.joblib')}))
    oof=[None]*420;cuts=[]
    direct=rows(n/'direct.jsonl')
    for j,fold in enumerate(ids['folds']):
        cut=tune(fold['fit'],lambda i:inner[j,i])
        cuts.append(cut)
        for i in fold['held']:
            assert tr[i]['id']==sc[i]['id']==direct[i]['id']==data[i]['id']
            pp=direct[i]['positions']
            chosen=decide(sc[i]['positions'],sc[i]['scores'],cut,pp,(1<<len(pp))-1)
            oof[i]=display(data[i],chosen,tr[i]['prediction'],'joint_pair_v1')
    lines(out/'train_oof.jsonl',oof)
    summary=dict(cuts=cuts,first=first)
    for k,ix in [('oof',range(420)),('pilot',ids['pilot']),('none',[i for i,g in enumerate(gold) if not g]),
                 ('single',[i for i,g in enumerate(gold) if len(g)==1]),('double',[i for i,g in enumerate(gold) if len(g)==2])]:
        summary[k]=stats([gold[i] for i in ix],[actual_set(i,oof[i]['positions']) for i in ix])
    print('OOF',summary,flush=True)
    harness=Harness(folder)
    public=[];target={a['id']:a['content'] for a in rows(actual)}
    inp=rows(raw)
    assert len(inp)==560
    baseline=rows(f/'revised_train_fit_scores.jsonl')+rows(f/'revised_dev_scores.jsonl')
    pred0=rows(f/'revised_train_fit.jsonl')+rows(f/'revised_dev.jsonl')
    codes=m.predict([v for p,v in design])
    for i,(r,row,b) in enumerate(zip(data,inp,baseline,strict=True)):
        assert row['sample_id']==b['id']==r['id']==pred0[i]['id']
        # Anonymous, spurious labels. No even indirect use of the sample key for ranking.
        faux=dict(question_info=r['now'],history_info=r['h'],sample_id='anonymous',teacher='wrong',content='wrong',
                  gold=['9999'],prediction='wrong',selected=['wrong'])
        live=harness.predict(faux)
        assert live['id']=='anonymous'
        pp=decide(b['positions'],b['scores'],first,design[i][0],int(codes[i]))
        assert live['positions']==pp
        if i>=420:
            assert live['prediction']==pred0[i]['prediction']
        # Preserve held-out external diagnosis on SFT inputs. Only the retriever is in-sample.
        prompt=display(r,pp,pred0[i]['prediction'],'joint_pair_v1')
        if i>=420: assert {**live,'id':r['id']}==prompt
        public.append(prompt)
        if i%100==0:print('anonymous replay',i,flush=True)
    lines(out/'train_public.jsonl',public[:420]);lines(out/'dev.jsonl',public[420:])
    dump(out/'frozen.json',{k:sha(out/k) for k in ['train_public.jsonl','dev.jsonl','bundle/router.json']})
    summary['fit']=stats(gold,[actual_set(i,x['positions']) for i,x in enumerate(public[:420])])
    summary['dev_counts']=dict(Counter(len(x['positions']) for x in public[420:]))
    summary['anonymous']=560
    dump(out/'summary.json',summary)
    print(summary,flush=True)
    assert summary['fit']['exact']==420
    for i,x in enumerate(public):
        assert len(set(x['chosen']))==len(x['positions'])<=2
        assert fields(data[i]['now'])['qid'] not in x['chosen']
        if i<420: assert target[x['id']] not in x['public'][1]['content']
    print('exact match gate passed',flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    out,f,n=[HERE/p for p in sys.argv[1:]]
    out.mkdir()
    with (out/'run.log').open('x',encoding='utf8') as log,redirect_stdout(log),threadpool_limits(1):
        try:run(out,f,n)
        except BaseException:
            traceback.print_exc(file=log);dump(out/'status.json',dict(ok=False));raise
        dump(out/'status.json',dict(ok=True))
