"""Build student prompts before joining ANY target. Run from the project root."""
import sys, math, traceback, csv
from contextlib import redirect_stdout
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from .aligned_live import bank, render, validate, CAP, RULE
from .aligned_rank import OUT, SOURCE, fit
from .live import fields, packet
from .live_data import SRC,FOLD,PANEL
from .live_gpu import ROOT, read, rows, dump, sha
from .cardpool import lines, V
from ..study_cards.harness.learn import mentioned

RANK = OUT/'rank01'
RATE = .95

def calibrate(out, data, fold_ids):
    # Exclude each outer fold even from fitting the inner calibration models.
    # Reuse a pair of held-out groups symmetrically. No development labels here.
    pilot = set(read(PANEL)['fit'])
    ids = [i for i,r in enumerate(data[:420]) if r['id'] in pilot]
    assert len(ids)==len(pilot)==128
    train = rows(SRC/'sft_memory_first.jsonl')
    assert [r['id'] for r in data[:420]] == [t['sample_id'] for t in train]
    labels = [packet.data.assistant_target(t) for t in train]
    cache = {}
    thresholds = {}
    for j in range(6):
        results = []
        for i in ids:
            if fold_ids[i]==j: continue
            skip = tuple(sorted({j,fold_ids[i]}))
            if skip not in cache:
                fit_ids = [k for k in ids if fold_ids[k] not in skip]
                model = fit(data, labels, fit_ids,'relative')
                cache[skip] = model['weights']
                dump(out/('inner_'+'_'.join(map(str,skip))+'.json'),dict(ids=fit_ids, model=model))
            r = data[i]
            g = mentioned(labels[i]['content']) & {t['q'] for t in r['pool']}
            order = bank(r,cache[skip])
            # Mass strictly before the last required question. Include the boundary
            # item at inference. No labels means no calibration score for this student.
            pos = [p for p,t in enumerate(order) if t['q'] in g]
            assert len(pos)==len(g)
            score = sum(t['mass'] for t in order[:max(pos)]) if pos else None
            results.append(dict(i=i,key=r['id'],fold=fold_ids[i],gold=sorted(g),score=score))
        scores = sorted(x['score'] for x in results if x['score'] is not None)
        k = math.ceil((len(scores)+1)*RATE)
        thresholds[j] = min(scores[k-1],1.) if k<=len(scores) else 1.
        dump(out/f'calibration{j}.json',dict(rows=results,k=k,n=len(scores),threshold=thresholds[j]))
        print(j,len(scores),thresholds[j],flush=True)
    return thresholds

def stats(gs, choices):
    valid = [(set(g),set(c)) for g,c in zip(gs,choices,strict=True) if g]
    return dict(people=len(gs), labelled=len(valid), refs=sum(len(g) for g,c in valid),
                shown=sum(map(len,choices)), maximum=max(map(len,choices)), hits=sum(len(g&c) for g,c in valid),
                full=sum(g<=c for g,c in valid), any=sum(bool(g&c) for g,c in valid),
                exact=sum(g==c for g,c in valid), no_reference=len(gs)-len(valid))

def build(out):
    feature = SOURCE/'pool01/features.joblib'
    assert sha(feature)==read(SOURCE/'pool01/status.json')['pool']
    assert read(RANK/'selection.json')['chosen']=='relative'
    src = ROOT/'pool01/public.jsonl'
    files = [feature, FOLD, PANEL, SRC/'sft_memory_first.jsonl', src,
             *(RANK/f'models{j}.json' for j in range(6)),
             *(SOURCE/f'fit420/diag{j}.joblib' for j in range(6)),
             *(Path(__file__).with_name('aligned_'+k+'.py') for k in ('live','rank','build'))]
    dump(out/'config.json',dict(inputs={str(f):sha(f) for f in files},profile=RULE,cap=CAP,rate=RATE,api=0,gpu=0))
    data=joblib.load(feature)
    raw=rows(src)
    ids=[t['id'] for t in data]
    assert ids==[x['sample_id'] for x in raw] and len(ids)==560
    folds=read(FOLD)
    assert folds['ids']==ids[:420]
    fold_ids={i:j for j,f in enumerate(folds['folds'],1) for i in f['held']}
    assert sorted(fold_ids)==list(range(420))
    dump(out/'manifest.json',dict(train=ids[:420],dev=ids[420:],folds=folds['folds']))
    thresholds=calibrate(out,data,fold_ids)
    weights={j:read(RANK/f'models{j}.json')['relative']['weights'] for j in range(6)}
    models={j:joblib.load(SOURCE/f'fit420/diag{j}.joblib') for j in range(6)}
    dump(out/'aps.json',dict(threshold=thresholds[0],weights=weights[0],profile=RULE))
    public=[]
    for i,r in enumerate(data):
        row=validate(raw[i])
        assert row['question_info']==r['now'] and row['history_info']==r['h']
        j=fold_ids.get(i,0)
        t=render(r,weights[j],models[j],thresholds[j])
        assert len(set(t['positions']))==len(t['positions'])<=CAP
        assert fields(r['now'])['qid'] not in t['chosen']
        public.append(dict(fold=j,**t))
    lines(out/'train_public.jsonl',public[:420])
    lines(out/'dev.jsonl',public[420:])
    dump(out/'frozen.json',{k:sha(out/k) for k in ['train_public.jsonl','dev.jsonl','aps.json']})
    print('Predictions frozen.',flush=True)
    # Independent evidence checks only after freezing. Never modify student inputs below.
    targets={t['id']:t for t in rows(ROOT/'pack02/retain/sft420.jsonl')}
    meta={t['id']:t for t in rows(V/'freeze03/audit.jsonl')}
    summary={}
    for split,off,n in [('train',0,420),('dev',420,140)]:
        refs=rows(SOURCE/f'align03/{split}.jsonl')
        legacy=rows(SOURCE/f'release02/{split}_sft420.jsonl')
        section=public[off:off+n]
        supervision=[]; report=[]; missing=[]; legacy_all=[]
        for i,(x,y,l) in enumerate(zip(section,refs,legacy,strict=True),1):
            r=data[i+off-1]
            key=x['id']
            assert y['id']==key==l['id']==r['id'] and l['prediction']==x['prediction']
            raw_history=r['h']
            selected=[raw_history[p-1] for p in x['positions']]
            legacy_all.append([fields(raw_history[p-1])['qid'] for p in l['positions']+l['support']])
            needed=[]; content=''
            if split=='train':
                need=[s['record'] for s in meta[key]['selected']]
                needed=[fields(t)['qid'] for t in need]
                if not set(need)<=set(selected): missing.append(i)
                content=targets[key]['content']
                supervision.append(dict(key=key,selected=selected,needed=needed,content=content,prompt=x['public']))
            ranks={t['q']:k for k,t in enumerate(x['bank'],1)}
            missed=sorted(set(y['gold'])-set(x['chosen']))
            report.append(dict(i=i,key=key,original=y['gold'],selected=x['chosen'],missed=missed,
                               ranks={q:ranks.get(q) for q in y['gold']},needed=needed,current=r['now'],
                               historical=[raw_history[p-1] for p in x['positions']],
                               omitted_records=[v for v in raw_history if fields(v)['qid'] in missed],
                               original_text=y['text'],content=content))
        if split=='train':
            lines(out/'train.jsonl',supervision)
            summary['v2']=dict(missing=missing,required=sum(len(s['needed']) for s in supervision),
                               people=sum(bool(s['needed']) for s in supervision))
            if not missing:
                lines(out/'sft420.jsonl',[{k:t[k] for k in ('id','public','prediction')}|{'content':s['content']}
                     for t,s in zip(section,supervision,strict=True)])
        lines(out/f'{split}_comparison.jsonl',report)
        with (out/f'{split}.csv').open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow('序号 样本 原始专家题号 入卡题号 遗漏题号 专家题在候选中排名 修订稿题号 当前题 入卡历史 漏选原文 专家原文 训练正文'.split())
            for t in report: w.writerow(t.values())
        g=[t['gold'] for t in refs]
        variants=dict(legacy=legacy_all,aligned=[t['chosen'] for t in section],
                      index_only=[[a['q'] for a in t['bank']] for t in section])
        summary[split]={name:stats(g,v) for name,v in variants.items()}
        print(split,summary[split],flush=True)
    dump(out/'summary.json',summary)
    assert not summary['v2']['missing'], summary['v2']['missing']
    assert all(sha(out/k)==v for k,v in read(out/'frozen.json').items())

if __name__=='__main__':
    out=OUT/sys.argv[1]
    out.mkdir()
    with (out/'run.log').open('x',encoding='utf8') as log, redirect_stdout(log),threadpool_limits(1):
        try:
            build(out)
        except BaseException:
            traceback.print_exc(file=log)
            dump(out/'status.json',dict(ok=False))
            raise
        dump(out/'status.json',dict(ok=True))
