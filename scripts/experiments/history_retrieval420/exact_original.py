"""Exact-set retrieval, conditioned on public events only. No reference or teacher at prediction."""
from pathlib import Path
import sys, traceback
from contextlib import redirect_stdout
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits
import joblib

from .live_data import B, FOLD, PANEL
from .live_gpu import read, rows, sha, dump
from .aligned_rank import SOURCE, OUT, SRC, fields, packet, mentioned, lines, subset
from .aligned_live import validate, prepare, GUIDE
from .live import SLOT, diagnose, messages

ROOT = B/'exact_harness_20261222_r1/original'
K = 4
BASE = OUT/'rank01'
VARIANTS = ('rank1','set59','set_context')
# Unnumbered references are not absence labels. Compare both readings.
RULES = ('one','map_explicit','map_literal')


def public_features(r):
    s = subset(r, True)
    # One latent choice per question. Use latest recorded attempt, never a guessed one.
    latest = {a['q']:i for i,a in enumerate(s['pool'])}
    idx = sorted(latest.values())
    x = s['x'][idx]
    q = [s['pool'][i]['q'] for i in idx]
    positions = [s['pool'][i]['pos'] for i in idx]
    n = len(x)
    right = x[:,4]
    minutes = np.expm1(x[:,5])*1440
    extra, group = [], [1., np.log1p(n)/3, len(r['now'].split('\n知识点:')[0])/250]
    for g in (x[:,3], x[:,27], x[:,17], minutes<60):
        mask = g>0
        for a in (mask, mask & (right>0)):
            count = a.sum()
            group += [np.log1p(count)/3, count==0, count==1, count==2]
            j = np.cumsum(a)
            extra += [a*(j==1), a*(j==count), a/(1+count-j)]
    for arr in (x[:,0], x[:,1], x[:,31], x[:,33]):
        v = arr.max(initial=0.)
        group.append(v)
        extra += [arr/(v+.01), (arr>0)*(arr==v)*right]
    for a in (minutes<2, minutes<30, minutes<1440, minutes>=5760):
        extra += [a, a*right]
    extra += [np.log1p([len(r['h'][i-1].split('\n知识点:')[0]) for i in positions])/5]
    return dict(x=np.column_stack([x,*extra]), u=np.array(group), q=q, pos=positions)


def terms(v):
    """Prefix elementary symmetric polynomials with the empty prefix included."""
    p = [np.ones_like(v)]
    for _ in range(K-1):
        p.append(np.cumsum(p[-1]*v, axis=1))
        p[-1][:,1:] = p[-1][:,:-1].copy()
        p[-1][:,0] = 0.
    e = np.stack([(v*b).sum(1) for b in p],1)
    return p,e


def objective(samples, gold, dim):
    n = len(samples)
    lengths = [len(r['q']) for r in samples]
    mask = np.arange(max(lengths))[None,:] < np.array(lengths)[:,None]
    x = np.concatenate([r['x'][:,:dim] for r in samples])
    y = np.array([int(q in g) for r,g in zip(samples,gold) for q in r['q']])
    z = np.array([len(g) for g in gold])
    assert z.max()<=K and y.sum()==z.sum()
    keep = z>0
    u = np.array([r['u'] for r in samples])
    c = u.shape[1]
    # Class zero is the reference category. Lower penalty on the intercept.
    penalty = np.ones((c,K))
    penalty[0] = .1
    def fn(theta):
        w = theta[:dim]
        a = theta[dim:].reshape(c,K)
        L = np.full(mask.shape,-np.inf)
        L[mask] = x@w
        L -= np.maximum(L.max(1,keepdims=True),0.)
        v = np.exp(L)
        p,e = terms(v)
        b = terms(v[:,::-1])[0]
        b = [h[:,::-1] for h in b]
        denom = e[keep,z[keep]-1]
        loss = np.log(denom).sum() - L[mask]@y + .5*w@w
        g = np.zeros_like(v)
        for k in range(1,K+1):
            ii = z==k
            g[ii] = (v[ii] * sum(p[j][ii]*b[k-1-j][ii] for j in range(k))
                     /e[ii,k-1,None])
        gw = (g[mask]-y)@x + w
        h = np.column_stack([np.zeros(n),u@a])
        ll = logsumexp(h,axis=1)
        loss += (ll-h[np.arange(n),z]).sum()+.5*(penalty*a*a).sum()
        probs = np.exp(h-ll[:,None])
        probs[np.arange(n),z] -= 1.
        ga = u.T@probs[:,1:] + penalty*a
        return loss, np.r_[gw,ga.ravel()]
    return fn, np.zeros(dim+c*K)


def fit(samples, gold, mode):
    dim = 59 if mode=='set59' else samples[0]['x'].shape[1]
    fn, x = objective(samples,gold,dim)
    loss, grad = fn(x)
    result = minimize(fn,x,jac=True,method='L-BFGS-B',options={'maxiter':600,'ftol':1e-12})
    assert result.success and result.fun<loss and np.linalg.norm(result.jac)<.01
    direction = np.random.default_rng(0).standard_normal(x.shape)
    direction /= np.linalg.norm(direction)
    t = result.x/2
    fd = (fn(t+direction*1e-5)[0]-fn(t-direction*1e-5)[0])/(2e-5)
    gap = abs(fd-fn(t)[1]@direction)
    assert gap < 1e-5
    return dict(mode=mode,n=len(samples),positive=sum(bool(g) for g in gold),
                initial=float(loss),loss=float(result.fun),iterations=result.nit,
                initial_grad=float(np.linalg.norm(grad)),grad=float(np.linalg.norm(result.jac)),
                finite_difference=float(gap),weights=result.x[:dim].tolist(),
                count=result.x[dim:].reshape(-1,K).tolist())


def predict(s,model):
    w = model['weights']
    scores = s['x'][:,:len(w)]@w
    order = np.argsort(-scores, kind='stable')[:K]
    out = dict(q=[s['q'][i] for i in order], pos=[s['pos'][i] for i in order])
    if not len(order):
        return dict(**out, one=0,map_explicit=0,map_literal=0)
    if model['mode']=='rank1':
        return dict(**out,one=1)
    a = np.r_[0.,s['u']@model['count']][:len(order)+1]
    logits = scores - scores.max()
    e = terms(np.exp(logits[None,:]))[1][0,:len(order)]
    # Exact MAP over all unordered sets, including noncontiguous subsets.
    # At any fixed size k the sum of k largest item scores wins.
    b = a + np.r_[0.,np.cumsum(logits[order])-np.log(e)]
    return dict(**out,one=1,map_explicit=int(b[1:].argmax()+1),map_literal=int(b.argmax()),
                count_prob=softmax(a).tolist(), set_prob=np.exp(b-logsumexp(a)).tolist())


def extract(s,model,rule):
    pred = predict(s,model)
    k = pred[rule]
    return dict(chosen=pred['q'][:k],positions=pred['pos'][:k])


class Harness:
    def __init__(self,folder,mode='explicit'):
        folder = Path(folder)
        from .official_live import Harness as Frozen
        self.base = Frozen(SOURCE/'release02/bundle')
        frozen = read(folder/'frozen.json')
        if frozen['code']!=sha(Path(__file__)) or frozen['models']!=sha(folder/'models0.json'):
            raise ValueError('Version mismatch')
        variant, self.rule = frozen['selection'][mode].split('/')
        self.model = read(folder/'models0.json')[variant]
    def predict(self,row):
        r = prepare(validate(row),self.base.paths)
        pred = extract(public_features(r),self.model,self.rule)
        card = dict(r['card'])
        card.pop('同题型相关历史',None)
        pos = pred['positions']
        card[SLOT]=[r['h'][i-1] for i in pos]
        card['原始历史位置']=pos
        card['与当前题同刻的历史位置']=[i for i in pos if i in r['tied']]
        diag = diagnose(r['v'],self.base.model)
        public = messages(r['now'],dict(prediction=diag,card=card))
        public[0]['content'] += GUIDE
        return dict(id=r['id'],prediction=diag,public=public,**pred)

def labels(r, content):
    import re
    return (mentioned(content)|set(re.findall(r'题[（(](\d+)[）)]',content))|set(re.findall(r'(\d+)题',content))) & {a['q'] for a in r['pool']}


def metrics(pred,gold):
    res = Counter()
    for t,g in zip(pred,gold,strict=True):
        a = set(t['chosen'])
        assert len(a)==len(t['chosen'])
        res.update(dict(n=1,explicit=int(bool(g)),exact=int(bool(g) and a==g),
                        literal=int(a==g),unknown_empty=int(not g and not a),shown=len(a),
                        missing=len(g-a),extra=len(a-g),gold=len(g),correct=len(g&a),
                        extra_only=int(bool(g) and g<a),missing_only=int(bool(g) and a<g),
                        mixed=int(bool(g-a and a-g))))
    return dict(res)


def compare(out,name,preds,gold,selected=None):
    results = {}
    for key in preds[0]['choices']:
        results[key]=metrics([p['choices'][key] for p in preds],gold)
        print(name,key,results[key],flush=True)
    dump(out/f'{name}_scores.json',results)
    if selected:
        key=selected['explicit']
        lines(out/f'{name}_scored.jsonl',[
            dict(id=t['id'],fold=t['fold'],**t['choices'][key],gold=sorted(g),
                 missing=sorted(g-set(t['choices'][key]['chosen'])),
                 extra=sorted(set(t['choices'][key]['chosen'])-g),
                 exact=set(t['choices'][key]['chosen'])==g if g else None)
            for t,g in zip(preds,gold,strict=True)])
    return results


def run(out):
    pool=SOURCE/'pool01/features.joblib'
    train=SRC/'sft_memory_first.jsonl'
    paths=[Path(__file__),FOLD,PANEL,pool,train,*[BASE/f'models{i}.json' for i in range(6)]]
    dump(out/'config.json',dict(seed=0,api=0,gpu=0,inputs={str(p):sha(p) for p in paths},
         candidates=VARIANTS,rules=RULES,selection='max OOF exact, tie break on correct then fewer displayed'))
    assert read(SOURCE/'pool01/status.json')['pool']==sha(pool)
    data=joblib.load(pool)
    ids=[r['id'] for r in data]
    qs=[fields(r['now'])['qid'] for r in data]
    assert len(ids)==len(set(x.split('||')[0] for x in ids))==560
    tr=rows(train)
    folds=read(FOLD)
    pilot=read(PANEL)['fit']
    assert ids[:420]==[a['sample_id'] for a in tr]==folds['ids']
    assert len(set(pilot))==128 and set(pilot)<=set(ids[:420])
    dump(out/'manifest.json',dict(train=ids[:420],dev=ids[420:],folds=folds['folds'],pilot=pilot))
    gold=[labels(r,packet.data.assistant_target(t)['content']) for r,t in zip(data[:420],tr,strict=True)]
    print('training counts',Counter(map(len,gold)),gold[42],flush=True)
    assert sum(map(len,gold))==393 and sum(map(bool,gold))==339 and gold[42]=={'1839'}
    s=[public_features(r) for r in data]
    assert all(g<=set(x['q']) for g,x in zip(gold,s))
    def split(j,fit_ids,held):
        assert set(fit_ids)<=set(range(420)) and not set(fit_ids)&set(held)
        assert not {qs[i] for i in fit_ids}&{qs[i] for i in held}
        models={'rank1':dict(mode='rank1',weights=read(BASE/f'models{j}.json')['relative']['weights'])}
        for mode in VARIANTS[1:]:
            models[mode]=fit([s[i] for i in fit_ids],[gold[i] for i in fit_ids],mode)
            print('fit',j,mode,models[mode]['iterations'],flush=True)
        dump(out/f'models{j}.json',models)
        outrows=[]
        for i in held:
            choices = {}
            for mode,m in models.items():
                for rule in RULES[:1] if mode=='rank1' else RULES:
                    choices[mode+'/'+rule]=extract(s[i],m,rule)
            outrows.append(dict(id=ids[i],i=i,fold=j,choices=choices))
        return outrows
    oof=[]
    for j,f in enumerate(folds['folds'],1):
        oof+=split(j,f['fit'],f['held'])
    oof.sort(key=lambda t:t['i'])
    assert [t['id'] for t in oof]==ids[:420]
    lines(out/'train.jsonl',oof)
    scores=compare(out,'oof',oof,gold)
    selection={mode:max(scores,key=lambda k:(scores[k][field],scores[k]['correct'],-scores[k]['shown']))
               for mode,field in [('explicit','exact'),('literal','literal')]}
    dump(out/'selection.json',selection)
    print(selection,flush=True)
    dev=split(0,list(range(420)),list(range(420,560)))
    lines(out/'dev.jsonl',dev)
    dump(out/'frozen.json',dict(code=sha(Path(__file__)),selection=selection,
         models=sha(out/'models0.json'),dev=sha(out/'dev.jsonl'),train=sha(out/'train.jsonl')))
    refs=SOURCE/'align03/dev.jsonl'
    dr=rows(refs)
    assert ids[420:]==[r['id'] for r in dr]
    dgold=[set(r['gold']) for r in dr]
    assert sum(map(len,dgold))==132 and sum(map(bool,dgold))==112
    diffs=[(j,sorted(g),sorted(labels(r,t['text']))) for j,(g,r,t) in enumerate(zip(dgold,data[420:],dr)) if g!=labels(r,t['text'])]
    dump(out/'dev_label_check.json',diffs)
    ii=[ids.index(a) for a in pilot]
    for name,p,g in [('train',oof,gold),('panel128',[oof[i] for i in ii],[gold[i] for i in ii]),('dev',dev,dgold)]:
        compare(out,name,p,g,selection)
    assert sha(out/'dev.jsonl')==read(out/'frozen.json')['dev']
    return dict(ok=True,train=420,dev=140,api=0,gpu=0,dev_refs=sha(refs),label_diffs=diffs)


if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'run.log').open('x',encoding='utf8') as f,redirect_stdout(f),threadpool_limits(1):
        try:
            dump(dest/'status.json',run(dest))
        except BaseException:
            traceback.print_exc(file=f)
            dump(dest/'status.json',dict(ok=False))
            raise
