"""Full public readout and an independent identical-input manifest check."""
from .compare import *
from ..time_binding.full_audit import summarize_reply
from ..citation_value.ground import grounding,unpack
from ..math_weight.chronology import data,src
from itertools import combinations
import random
def summary(rows,fields):
    reports={'n':len(rows),'q':len({x['q'] for x in rows})}
    for k in fields:
        values={a:[int(x[a][k]) for x in rows] for a in ORDER}
        reports[k]=d={a:sum(v) for a,v in values.items()}
        for a in ORDER[:-1]:
            diff=[y-x for x,y in zip(values[a],values['paired'])]
            d['paired_vs_'+a]=describe(diff,[t['q'] for t in rows])
    return reports
def parts(x,z,tok):
    v=summarize_reply(x,z,tok)
    text=v['text']
    numbered=bool(re.search(r'\[\d+\]',text))
    return dict(**v,numbered=numbered,cue=bool(CUE.search(text)),neutral=text.startswith(NEUTRAL),
        unclosed='[' in text and text.rfind('[')>text.rfind(']'))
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
    assert m['entry']==sha(Path(__file__).with_name('full_panel.py'))
    for k,v in m['files'].items():assert sha(p/k)==v
    dev=read(p/'dev.jsonl')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    ref=FOLDERS[0]/'generate/responses.jsonl'
    assert sha(ref)==m['raw'] and sha(p/'dev.jsonl')==sha(TB/'full_panel01/dev.jsonl')
    assert verify(TB/'full01/result')['inputs']==sha(TB/'full_panel01/manifest.json')
    assert verify(TB/'limits03') and verify(TB/'compare01')
    refs=read(TB/'limits03/paired.jsonl')
    old=read(TB/'compare01/dev.jsonl')
    allrows={'uniform':read(ref),'fixed':read(TB/'full01/result/fixed_dev.jsonl')}
    log=(f/'run.log').read_text('utf8')
    assert load(BASE/'audit_fit01/verified.json')['done']==sha(BASE/'fit01/result/done.json')
    verify(BASE/'fit01/result')
    short={}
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
        assert check['short_match']==sum(x['tokens'][:16]==y['tokens'] for x,y in zip(allrows[arm],short[arm],strict=True))
    data.verify(src)
    assert all(len(v)==140 for v in [dev,*allrows.values(),*short.values()])
    paired=[]
    for j,(x,h,g,w) in enumerate(zip(dev,read(src/data.DEV_PROMPTS),refs,old,strict=True)):
        cur,history=unpack(h)
        assert x['id']==h['sample_id']==g['id']==w['id'] and cur==split(x)[0] and len(history)==199
        item=dict(number=j+1,id=x['id'],q=x['q'],prediction=x['prediction'],available=g['available'],empty=not split(x)[1][H])
        for arm in ORDER:
            r=allrows[arm][j]
            v=parts(x,r,tok)
            prefix=short[arm][j]['content'] if arm in ARMS else w[arm]['text']
            same=r['tokens'][:16]==short[arm][j]['tokens'] if arm in ARMS else tok.decode(r['tokens'][:16])==prefix
            gr=grounding(x,history,v['text'])
            v.update(same16=same,early=status(x,prefix)['hit'],absent=bool(gr['absent']),any_out=gr['any_out'],
                ref=bool(set(v['refs']) & set(g['ref']) & set(g['shared_counts'])))
            item[arm]=v
        paired.append(item)
    write(out/'paired.jsonl',paired)
    report=summary(paired,['hit','stale','clean','safe','safe_clean','wrong','outside','silent','conflict','empty','cap','eos','just','past','first_record','n','same16','early','neutral','absent','any_out','ref','unclosed'])
    save(out/'summary.json',report)
    pool={};rng=random.Random(1216)
    for i,x in enumerate(dev):
        if split(x)[1][H]:pool.setdefault(x['q'],[]).append(i)
    assert m['indices']==rng.sample([rng.choice(pool[k]) for k in sorted(pool)],32)
    sample=read(p/'sample.jsonl')
    assert len(sample)==64
    trials={};matched=[]
    for a,info in {**m['prior'],**m['models']}.items():
        assert [int(k) for k in re.findall('^'+a+r'_sample (\d+) 64 ',log,re.M)]==[16,32,48,64]
        observed=trials[a]=read(o/(a+'_sample.jsonl'))
        pilot=read(o/(a+'_trial.jsonl'))
        assert len(observed)==64 and len(pilot)==8
        for t,z in zip(sample[:8],pilot,strict=True):parts(t,z,tok)
        assert load(o/(a+'_sample_check.json'))==dict(weight=info['sha'],updates=0,same8=sum(x==z for x,z in zip(observed[:8],pilot)))
    for j,i in enumerate(m['indices']):
        x,y=sample[2*j:2*j+2]
        assert dev[i]==x and y['id']==x['id'] and split(x)[::2]==split(y)[::2] and split(x)[1][H] and not split(y)[1][H]
        item=dict(number=i+1,q=x['q'],id=x['id'])
        for a in ORDER:
            u,v=[parts(t,z,tok) for t,z in zip([x,y],trials[a][2*j:2*j+2],strict=True)]
            hit=u['safe'] and not v['numbered']
            item[a]=dict(visible=u,blank=v,joint=hit,strict=hit and not v['cue'] and not v['empty'],
              safe=u['safe'],number=v['numbered'],cue=v['cue'],cap=v['cap'],unclosed=v['unclosed'],
              delayed=v['numbered'] and not bool(re.search(r'\[\d+\]',tok.decode(trials[a][2*j+1]['tokens'][:16]))),
              changed=u['text']!=paired[i][a]['text'],neutral=v['neutral'],empty=v['empty'])
        matched.append(item)
    write(out/'matched.jsonl',matched)
    d2=summary(matched,['joint','strict','safe','number','cue','cap','unclosed','delayed','changed','neutral','empty'])
    save(out/'matched.json',d2)
    for tag,t in [('dev',report),('paired',d2)]:print(tag,{k:[v[a] for a in ORDER] for k,v in t.items() if isinstance(v,dict)})
    save(out/'verified.json',dict(ok=True,stage=stage,done=sha(o/'done.json'),code=sha(Path(__file__)),panel=sha(p/'manifest.json'),
        api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
