"""Prepare paired SFT data locally. No training, launch, or network."""
import json, sys, shutil, traceback, hashlib
from pathlib import Path
from contextlib import redirect_stdout
from statistics import mean

BASE = Path('outputs/pa_opsd')
LIVE = BASE/'live_harness_20261222_r1'
OLD = LIVE/'pack02/retain'
GPU = LIVE/'train02_retain_formal/result'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def rows(p): return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def lines(p,x):
    with p.open('x',encoding='utf8') as f:
        for item in x: print(json.dumps(item,ensure_ascii=False),file=f)

def run(out,src):
    from transformers import AutoTokenizer
    assert read(src/'status.json')['ok']
    pins=read(src/'frozen.json')
    for k,v in pins.items(): assert sha(src/k)==v
    old=read(OLD.parent/'verified.json')['retain']
    cfg=read(GPU/'config.json')
    assert sha(OLD/'runner.py')==old['code']==cfg['entry']
    assert sha(OLD/'manifest.json')==old['manifest']==cfg['pin']
    for k,v in read(OLD/'manifest.json')['hashes'].items(): assert sha(OLD/(k+'.jsonl'))==v
    assert cfg['batch']==4 and cfg['lr']==5e-5 and cfg['seed']==42
    meta=BASE/'minimal420_20261222_r1/freeze03/audit.jsonl'
    actual=rows(GPU/'rollouts.jsonl')
    assert [r['id'] for r in actual]==cfg['ids']
    needs={r['id']:[e['record'] for e in r['selected']] for r in rows(meta)}
    save(out/'config.json',dict(source=str(src),pins=pins,old=old,entry=sha(Path(__file__)),
        evidence=sha(meta),prior=sha(GPU/'rollouts.jsonl'),api=0,gpu=0))
    tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    lengths=[]; summary={}; checkrows=[]
    d=out/'paired'; d.mkdir()
    profiles=set()
    assert not set(cfg['ids'])&set(cfg['dev'])
    for split,fn,ids,n in [('sft420','train_public',cfg['ids'],420),('dev','dev',cfg['dev'],140)]:
        before=rows(OLD/(split+'.jsonl'))
        assert [r['id'] for r in before]==ids
        raw=rows(src/(fn+'.jsonl'))
        lookup={r['id']:j for j,r in enumerate(raw)}
        assert len(raw)==len(lookup)==len(ids)==n and set(lookup)==set(ids)
        vals=[]; data=[]
        for j,r in enumerate(before):
            key=r['id']; k=lookup[key]; x=raw[k]
            profiles.add(x['profile'])
            t={a:x[a] for a in ('id','prediction','public')}
            assert [m['role'] for m in t['public']]==['system','user']
            def parts(v): return v['public'][1]['content'].split('学情记录\n',1)
            now,s=parts(t)
            assert now==parts(r)[0] and '\n预测诊断：'+t['prediction']+'\n' in s
            card=json.loads(s.splitlines()[0])
            hist=card['可引用历史']
            assert x['positions']==card['原始历史位置']
            assert len(hist)==len(set(x['positions']))==len(x['positions'])
            msg=tok.apply_chat_template(t['public'],tokenize=False,add_generation_prompt=True)
            prompt=tok.encode(msg,add_special_tokens=False)
            required=[]; budget=192
            if split=='sft420':
                required=needs[key]
                assert all(y in hist for y in required),key
                t['content']=r['content']
                ans=tok.encode(t['content'],add_special_tokens=False)+[tok.eos_token_id]
                assert ans==actual[j]['tokens']
                assert tok.encode(msg+t['content']+tok.eos_token,add_special_tokens=False)==prompt+ans
                budget=len(ans)
            assert len(prompt)+budget<=32768
            lengths.append([key,len(prompt),budget]); data.append(t)
            vals.append(dict(id=key,split=split,paired_row=j+1,source_row=k+1,
                step=j//4+1 if split=='sft420' else None,diagnosis_changed=r['prediction']!=t['prediction'],
                prompt_changed=r['public']!=t['public'],required=len(required),shown=len(hist),tokens=len(prompt)))
        lines(d/(split+'.jsonl'),data)
        checkrows+=vals
        summary[split]=dict(n=n,moved=sum(v['paired_row']!=v['source_row'] for v in vals),
            diagnosis=sum(v['diagnosis_changed'] for v in vals),prompts=sum(v['prompt_changed'] for v in vals),
            evidence=sum(v['required'] for v in vals),mean_prompt=round(mean(v['tokens'] for v in vals),1))
        print(split,summary[split],flush=True)
    assert len(profiles)==1
    lines(out/'checks.jsonl',checkrows)
    save(d/'lengths.json',lengths)
    shutil.copyfile(OLD/'revision.json',d/'revision.json')
    save(d/'manifest.json',dict(arm='paired',hashes={k:sha(d/(k+'.jsonl')) for k in ('sft420','dev')}))
    pin=sha(d/'manifest.json')
    b=(OLD/'runner.py').read_bytes()
    assert b.count(old['manifest'].encode())==1
    code=b.replace(old['manifest'].encode(),pin.encode())
    compile(code,'runner.py','exec')
    (d/'runner.py').write_bytes(code)
    receipt=dict(code=sha(d/'runner.py'),manifest=pin,maximum=max(a+n for _,a,n in lengths),budget=sum(x[2] for x in lengths[:420]))
    assert receipt['budget']==69574 and summary['sft420']['evidence']==361
    summary.update(profile=profiles.pop(),**receipt)
    save(out/'verified.json',dict(paired=receipt))
    save(out/'summary.json',summary)
    print(summary)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    out,src=map(Path,sys.argv[1:])
    out.mkdir(parents=True)
    with (out/'run.log').open('x',encoding='utf8') as f,redirect_stdout(f):
        try: run(out,src)
        except BaseException:
            traceback.print_exc(file=f); save(out/'status.json',dict(ok=False)); raise
        save(out/'status.json',dict(ok=True))
