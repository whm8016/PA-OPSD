"""Package calibrated and high-recall policies separately. Validate actual student prompts."""
from contextlib import redirect_stdout
from pathlib import Path
import csv, json, shutil, statistics, sys, traceback
import joblib
from threadpoolctl import threadpool_limits

from .aligned_build import OUT, SOURCE, RANK, stats
from .aligned_live import signature, Harness, render, validate
from .live_gpu import sha, read, rows, dump, ROOT
from .cardpool import lines, V
from .live import fields, SLOT

def run(out, src):
    assert read(src/'status.json')['ok']
    assert all(sha(src/k)==v for k,v in read(src/'frozen.json').items())
    # One global, exploratory depth taken from the full OOF training rank distribution.
    # No per-student expansion based on the desired output.
    ranks=[i for row in rows(src/'train_comparison.jsonl') for i in row['ranks'].values()]
    assert len(ranks)==392 and all(ranks)
    depth=max(ranks)
    dump(out/'config.json',dict(input=str(src),frozen=sha(src/'frozen.json'),depth=depth,
        reference=sha(src/'train_comparison.jsonl'),api=0,gpu=0,code=sha(Path(__file__))))
    shutil.copyfile(src/'manifest.json',out/'manifest.json')
    for k in ['adaptive','cover']:
        b=out/k
        shutil.copytree(SOURCE/'release02/bundle',b)
        policy=read(src/'aps.json')
        if k=='cover':
            policy.update(depth=depth,profile=f'shared-top{depth}+strict-anchors-v1')
        dump(b/'aps.json',policy)
        dump(b/'aligned.json',signature(b))
        Harness(b)
    data=joblib.load(SOURCE/'pool01/features.joblib')
    fold={i:j for j,f in enumerate(read(out/'manifest.json')['folds'],1) for i in f['held']}
    weights={j:read(RANK/f'models{j}.json')['relative']['weights'] for j in range(6)}
    models={j:joblib.load(SOURCE/f'fit420/diag{j}.joblib') for j in range(6)}
    public=[]
    previous=rows(src/'train_public.jsonl')+rows(src/'dev.jsonl')
    for i,r in enumerate(data):
        j=fold.get(i,0)
        threshold=read(src/f'calibration{j}.json')['threshold']
        assert dict(fold=j,**render(r,weights[j],models[j],threshold))==previous[i]
        x=render(r,weights[j],models[j],threshold,depth)
        assert x['id']==previous[i]['id'] and x['prediction']==previous[i]['prediction']
        assert all(a['q'] in x['chosen'] for a in x['bank'][:depth])
        public.append(dict(fold=j,**x))
    lines(out/'train_public.jsonl',public[:420])
    lines(out/'dev.jsonl',public[420:])
    dump(out/'frozen.json',{k:sha(out/k) for k in ['train_public.jsonl','dev.jsonl','cover/aligned.json','adaptive/aligned.json']})
    print('Published',depth,flush=True)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    targets={t['id']:t for t in rows(ROOT/'pack02/retain/sft420.jsonl')}
    meta={t['id']:t for t in rows(V/'freeze03/audit.jsonl')}
    result={}
    for part,offset,n in [('train',0,420),('dev',420,140)]:
        refs=rows(SOURCE/f'align03/{part}.jsonl')
        section=public[offset:offset+n]
        lengths=[]; train=[]; comparisons=[]; sft=[]
        g=[x['gold'] for x in refs]
        for i,(x,y) in enumerate(zip(section,refs,strict=True),1):
            a=previous[offset+i-1]
            r=data[offset+i-1]
            key=x['id']
            assert key==y['id']==r['id']
            hist=[r['h'][p-1] for p in x['positions']]
            assert len(set(x['positions']))==len(hist)
            assert [fields(t)['qid'] for t in hist]==x['chosen']
            assert fields(r['now'])['qid'] not in x['chosen']
            required=[]; content=''
            if part=='train':
                content=targets[key]['content']
                required=[v['record'] for v in meta[key]['selected']]
                assert set(required)<=set(hist)
                train.append(dict(key=key,selected=hist,needed=[fields(t)['qid'] for t in required],
                                  content=content,prompt=x['public']))
                sft.append(dict(id=key,public=x['public'],prediction=x['prediction'],content=content))
            row=dict(id=key,budget=192)
            for mode,record in [('cover',x),('adaptive',a)]:
                chat=record['public']
                card=json.loads(chat[1]['content'].split('学情记录\n')[1].splitlines()[0])
                assert card[SLOT]==[r['h'][p-1] for p in record['positions']]
                assert card['原始历史位置']==record['positions']
                assert card['与当前题同刻的历史位置']==[p for p in record['positions'] if p in r['tied']]
                p=tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
                enc=tok.encode(p,add_special_tokens=False)
                if part=='train':
                    ans=tok.encode(content,add_special_tokens=False)+[tok.eos_token_id]
                    assert tok.encode(p+content+tok.eos_token,add_special_tokens=False)==enc+ans
                    row['budget']=len(ans)
                row[mode]=len(enc)
                assert row[mode]+row['budget']<=32768
            lengths.append(row)
            ranking={z['q']:k for k,z in enumerate(x['bank'],1)}
            comparisons.append(dict(i=i,id=key,original=y['gold'],ranks={t:ranking.get(t) for t in y['gold']},
                        adaptive=a['chosen'],adaptive_miss=sorted(set(y['gold'])-set(a['chosen'])),
                        cover=x['chosen'],cover_miss=sorted(set(y['gold'])-set(x['chosen'])),
                        edited=[fields(t)['qid'] for t in required],current=r['now'],
                        evidence=[v for v in hist if fields(v)['qid'] in y['gold']],
                        original_text=y['text'],edited_text=content,adaptive_tokens=row['adaptive'],cover_tokens=row['cover']))
        if part=='train':
            assert sum(t['budget'] for t in lengths)==69574
            lines(out/'train.jsonl',train)
            lines(out/'sft420.jsonl',sft)
        lines(out/f'{part}_lengths.jsonl',lengths)
        lines(out/f'{part}_comparison.jsonl',comparisons)
        with (out/f'{part}.csv').open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow('序号 样本 原始专家题号 排名 动态卡题号 动态卡漏项 高召回卡题号 高召回漏项 修订稿题号 当前题 命中历史原文 专家原文 修订正文 动态输入词元 高召回输入词元'.split())
            for t in comparisons:
                w.writerow([json.dumps(z,ensure_ascii=False) if isinstance(z,(list,dict)) else z for z in t.values()])
        result[part]=dict(cover=stats(g,[x['chosen'] for x in section]),
            adaptive=stats(g,[t['adaptive'] for t in comparisons]),
            lengths={k:dict(mean=statistics.mean(t[k] for t in lengths),median=statistics.median(t[k] for t in lengths),
                       max_total=max(t[k]+t['budget'] for t in lengths)) for k in ['cover','adaptive']})
        print(part,result[part],flush=True)
    dump(out/'summary.json',result)

if __name__=='__main__':
    out=OUT/sys.argv[1]
    out.mkdir()
    with (out/'run.log').open('x',encoding='utf8') as log,redirect_stdout(log),threadpool_limits(1):
        try: run(out,OUT/sys.argv[2])
        except BaseException:
            traceback.print_exc(file=log)
            dump(out/'status.json',dict(ok=False))
            raise
        dump(out/'status.json',dict(ok=True))
