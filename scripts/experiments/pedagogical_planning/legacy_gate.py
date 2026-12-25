"""Recompute the training pilot and all policy switches. No development response included."""
from .common import *
from tokenizers import Tokenizer
from itertools import product
import subprocess as sp
def run(out):
    people=frozen()
    tok=Tokenizer.from_file(str(TOKENIZER))
    script=SRC/'teach_control.py';pilot=F/'teach_smoke03'
    spec=load(pilot/'payload/spec.json')['fixed']
    assert spec['base']['tokenizer.json']==sha(TOKENIZER)
    assert spec['files']['teach_gpu.py']==sha(script)
    assert spec==load(F/'teach_full01/payload/spec.json')['fixed']
    assert spec['adapter']==load(ORIGINAL/'verified.json')['adapter']
    assert spec['old']==sha(ORIGINAL/'generate/responses.jsonl')
    assert load(legacy('teach_check03','verified.json'))==load(pilot/'verified.json')
    assert load(pilot/'verified.json')['pass'] and load(pilot/'verified.json')['replay']==4
    a=load(F/'pilot_lock01.json')
    assert a['n']==24 and a['plan']==sha(CONTROL) and a['blind']==sha(legacy('pilot_blind01','samples.jsonl'))
    assert a['codes']==sha(F/'pilot_codes01.txt') and a['reasons']==sha(F/'pilot_reasons01.jsonl')
    assert datetime.datetime.fromisoformat(a['locked']).timestamp()<legacy('pilot_read01','counts.json').stat().st_mtime
    groups0=defaultdict(dict);reasons=rows(F/'pilot_reasons01.jsonl');code=read(F/'pilot_codes01.txt').strip()
    hidden=rows(F/'pilot_blind01/samples.jsonl');key=rows(F/'pilot_blind01/key.jsonl')
    pool=rows(C/'pilot_policy.jsonl')
    assert len({x['u'] for x in pool})==12 and all(x['u']<=420 for x in pool)
    gen={k:rows(pilot/'result'/('pilot_'+k+'.jsonl')) for k in ['ask','hint']}
    for n,(reason,mapping,b,c) in enumerate(zip(reasons,key,hidden,code,strict=True)):
        assert n==reason['number']==mapping['number']==b['number']
        assert b['text']==mapping['masked'] and c==reason['decision']
        arm=mapping['arm'];i=mapping['i'];raw=gen[arm][i]
        assert raw['id']==mapping['id']==pool[i]['id'] and spec['prefix'][arm]+b['text']==raw['content']
        assert raw['tokens'][-1] in [151643,151645]
        assert tok.decode(raw['generated'],skip_special_tokens=True)==b['text']
        groups0[i][arm]=reason
    cases=[];limits=[]
    for i,g in sorted(groups0.items()):
        row=pool[i];pair=g['ask']['decision']+g['hint']['decision']
        options={a+b for a,b in product(*[set(g[k]['decision']+g[k]['alternative']) for k in ('ask','hint')])}
        limits.append((options=={'AH'},'AH' in options))
        cases.append(dict(i=i,u=row['u'],q=row['q'],pair=pair,possible=sorted(options),**g))
    dump(out/'samples.jsonl',cases)
    pairs=Counter(x['pair'] for x in cases)
    assert len(cases)==12 and pairs==load(legacy('pilot_read01','counts.json'))['joint']
    assert pairs['AH']>=7 and pairs['HA']<=6
    dev=[]
    orig=model_data()
    inputs={k:rows(C/(k+'.jsonl')) for k in ['dev','dev_ask','dev_hint']}
    for j,p in enumerate(people):
        v=inputs['dev'][j]
        assert orig[j]['id']==v['id']==p['id'] and orig[j]['prompt']==public_ids(tok,v['public'])
        assert orig[j]['prediction']==p['prediction']==v['prediction']
        lengths=[]
        for k in ('ask','hint'):
            obj=inputs['dev_'+k][j]
            assert v['id']==obj['id'] and v['prediction']==obj['prediction']
            assert obj['public'][0]['content'].startswith(v['public'][0]['content'])
            assert obj['public'][1]['content'].startswith(v['public'][1]['content'].removesuffix('请直接写教学反馈。'))
            lengths.append(len(public_ids(tok,obj['public'])))
        assert lengths[0]==lengths[1]<32768-192
        dev.append(dict(u=p['u'],q=p['q'],cluster=p['cluster'],length=lengths[0],choice=p['choice'],strict=p['strict']))
    dump(out/'design.jsonl',dev)
    byq=defaultdict(set)
    for x in people:byq[x['q']].add(x['choice']['own'])
    stats={k:dict(n=len(g),clusters=len(set(x['cluster'] for x in g)),
            asks={rule:sum(x['choice'][rule]=='ask' for x in g) for rule in RULES}) for k,g in groups(people).items()}
    ready=dict(accepted=True,n=12,counts=pairs,reverse=pairs['HA'],uncertainty=[sum(v) for v in zip(*limits)],
         copy_match=True,design=stats,discordant_q=sum(len(v)==2 for v in byq.values()),
         discordant_n=sum(len(byq[t['q']])==2 for t in people),identical_policy=sum(len(set(t['choice'].values()))==1 for t in people),
         lock=sha(F/'pilot_lock01.json'),freeze=sha(C/'dev_policy.jsonl'),spec=sha(pilot/'payload/spec.json'),api=0)
    write(out/'verified.json',ready)
    print(pairs,ready['uncertainty'],stats)
