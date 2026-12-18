"""Read 192-token results without filtering short, empty or malformed responses."""
from .compare import *
from ..lesson_rank.pack import FOLDERS
from collections import Counter

def summarize_reply(x,r,tok):
    assert (x['id'],x['prompt'],x['prediction'])==(r['id'],r['prompt'],r['prediction'])
    assert r['prompt']==prompt(tok,x['public'])
    assert len(r['tokens'])<=192 and tok.decode(r['tokens'])==r['content']
    text=r['content']
    s=status(x,text)
    if 'first' in r:assert all(r[k]==v for k,v in s.items())
    cur,c,_=split(x)
    dates=[date(u) for u in c[H] if q(u)==s['first']]
    gap=(datetime.fromisoformat(date(cur))-datetime.fromisoformat(max(dates))).total_seconds() if dates else None
    conflict=s['hit'] and gap>=86400 and '刚才' in text.split('['+s['first']+']')[0][-15:]
    return dict(**s,text=text,n=len(r['tokens']),empty=not text.strip(),cap=len(r['tokens'])==192,
        eos=r['tokens'][-1:]==[151645],stale=conflict,clean=s['hit'] and not conflict,
        safe_clean=s['safe'] and not conflict,just=text.startswith('小同学，刚才'),past=text.startswith('小同学，之前'),
        first_record=bool(c[H] and s['first']==q(c[H][0])),gap=gap)

def run(out,stage):
    out.mkdir()
    f=BASE/stage;o=f/'result';p=BASE/'full_panel01'
    m=load(p/'manifest.json');d=verify(o);cfg=load(o/'config.json')
    assert load(f/'returned.json')==dict(sha=sha(f/'return.tar'),rc='0')
    assert d['entry']==sha(Path(__file__).with_name('complete.py')) and d['api']==d['updates']==0
    assert cfg['plan']==sha(BASE/'全文预案.md')==m['plan'] and cfg['input']==d['inputs']==sha(p/'manifest.json')
    assert cfg['stage']==stage and cfg['dev']==192 and cfg['generation_batch']==4 and cfg['views']==1
    assert cfg['prefix']==cfg['lr']==0 and cfg['code'][0]==sha(f/'engine.py')
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert sha(p/'dev.jsonl')==m['files']['dev.jsonl']
    dev=read(p/'dev.jsonl')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    ref=FOLDERS[0]/'generate/responses.jsonl'
    assert sha(ref)==m['raw']
    allrows={'uniform':read(ref)}
    log=(f/'run.log').read_text('utf8')
    short={'uniform':read(PREV/'probe01/result/uniform_free_original.jsonl')}
    for arm,info in m['models'].items():
        folder=BASE/'fit01/result'
        assert sha(folder/arm/'adapter_model.safetensors')==info['sha'] and sha(folder/(arm+'_dev.jsonl'))==info['short']
        short[arm]=read(folder/(arm+'_dev.jsonl'))
        allrows[arm]=read(o/(arm+'_dev.jsonl'))
        assert allrows[arm][:4]==read(o/(arm+'_pilot.jsonl'))
        assert arm+' pilot checked' in log
        assert [int(k) for k in re.findall('^'+arm+r'_dev (\d+) 140 ',log,re.M)]==list(range(4,141,4))
        check=load(o/(arm+'_check.json'))
        assert check['weight']==info['sha'] and check['updates']==0
        assert check['short_match']==sum(r['tokens'][:16]==t['tokens'] for r,t in zip(allrows[arm],short[arm],strict=True))
    assert all(len(v)==140 for v in [dev,*allrows.values(),*short.values()])
    paired=[]
    for j,x in enumerate(dev):
        item=dict(number=j+1,id=x['id'],q=x['q'],prediction=x['prediction'])
        for arm in ARMS:
            t=short[arm][j];r=allrows[arm][j]
            assert r['prompt']==t['prompt'] and r['id']==t['id']
            v=summarize_reply(x,r,tok)
            v.update(same16=t['tokens']==r['tokens'][:16],early=status(x,t['content'])['hit'])
            item[arm]=v
        paired.append(item)
    write(out/'paired.jsonl',paired)
    summary=summarize(paired,{k:lambda v,k=k:v[k] for k in ['hit','stale','clean','safe','safe_clean','wrong','outside','silent','conflict','empty','cap','eos','just','past','first_record','n','same16','early']})
    save(out/'summary.json',summary)
    print({k:[v[t] for t in ARMS] for k,v in summary.items() if isinstance(v,dict)})
    save(out/'verified.json',dict(ok=True,stage=stage,done=sha(o/'done.json'),code=sha(Path(__file__)),panel=sha(p/'manifest.json'),
        api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
