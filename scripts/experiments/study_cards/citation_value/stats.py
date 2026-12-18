"""Recompute all claims from greedy tokens rather than inferred logits."""
from .panel import *
from ..time_binding.probe_stats import describe
from ..time_binding.pack import PACK
import numpy as np
from collections import defaultdict

ARMS=['uniform','fixed']
def readout(x,r,num,other):
    assert q(split(x)[0])==num
    refs=[k for k in re.findall(r'\[(\d+)\]',r['content']) if k!=num]
    assert status(x,r['content'])=={k:r[k] for k in status(x,r['content'])}
    assert refs==r['refs']
    z=refs[0] if refs else None
    raw=next(iter(re.findall(r'\[(\d+)\]',r['content'])),None)
    visible={q(a) for a in split(x)[1][H]}
    delta=int(z)-int(num) if z else None
    own=delta in (-1,1)
    foreign=bool(z and abs(int(z)-int(other))==1)
    assert not (own and foreign) and not ((own or foreign) and z in visible)
    return dict(text=r['content'],first=z,current=num,cited=bool(z),exposed=z in visible,
        adjacent=own,other=foreign,net=int(own)-int(foreign),delta=delta,previous=delta==-1,
        next=delta==1,prefix=bool(z and len(z)==4 and z[:3]==num[:3]),raw_adjacent=bool(raw and abs(int(raw)-int(num))==1),
        explicit_current=num in re.findall(r'\[(\d+)\]',r['content']),hit=r['hit'])
def summarize(group):
    qs=[v['q'] for v in group]
    def stats(d):
        return dict(**describe(d,qs),equal_question=float(np.mean([np.mean([v for q0,v in zip(qs,d) if q0==k]) for k in set(qs)])))
    result=dict(n=len(group),q=len(set(qs)));changes={}
    for name in ARMS:
        arm={}
        for typ in ['visible','empty']:
            ab=[[v[name][typ+i] for i in '27'] for v in group]
            totals={k:sum(x[k] for pair in ab for x in pair) for k in ['cited','exposed','hit','adjacent','other','net','previous','next','prefix','raw_adjacent','explicit_current']}
            vals=[(x['net']+y['net'])/2 for x,y in ab]
            changes[name,typ]=np.array(vals)
            arm[typ]=dict(**totals,rate=stats(vals),both=sum(x['adjacent'] and y['adjacent'] for x,y in ab),
                same_direction=sum(x['adjacent'] and y['adjacent'] and x['delta']==y['delta'] for x,y in ab),
                changed=sum(x['first']!=y['first'] for x,y in ab))
        changes[name]=changes[name,'empty']-changes[name,'visible']
        arm['withdrawal']=stats(changes[name])
        result[name]=arm
    result['amplification']=stats(changes['fixed']-changes['uniform'])
    return result

def run(out,stage):
    out.mkdir()
    p=BASE/'probe_panel01';m=load(p/'manifest.json')
    f=BASE/stage;o=f/'result'
    assert load(f/'returned.json')==dict(sha=sha(f/'return.tar'),rc='0')
    info=verify(o);cfg=load(o/'config.json')
    assert cfg['base']==MODEL and cfg['generation_batch']==8 and cfg['dev']==16 and cfg['views']==4
    assert cfg['prefix']==cfg['lr']==info['updates']==info['api']==0
    joint=stage=='probe02'
    assert stage in ['probe01','probe02']
    assert info['entry']==sha(Path(__file__).with_name('joint.py' if joint else 'probe.py')) and cfg['code'][0]==sha(f/'engine.py')
    if joint:assert info['joint']==sha(BASE/'同批复核.md')
    assert cfg['input']==info['inputs']==sha(p/'manifest.json') and m['plan']==sha(BASE/'空卡实验.md')==cfg['plan']
    assert m['mapping']==sha(p/'mapping.jsonl') and m['code']==sha(Path(__file__).with_name('panel.py'))
    rows=read(p/'mapping.jsonl');log=(f/'run.log').read_text('utf8')
    assert len(rows)==len({v['id'] for v in rows})==140
    assert len({v['stem'] for v in rows})==len({v['q'] for v in rows})==92
    dev=read(TB/'full_panel01/dev.jsonl')
    blank=next(split(x)[1] for x in dev if not split(x)[1][H])
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    raw=BASE.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl'
    assert sha(raw)==m['raw']
    for t,v,w in zip(rows,read(raw),dev,strict=True):
        cur,hist=unpack(v)
        assert v['sample_id']==t['id']==w['id'] and t['q']==q(cur)
        assert not {t['stem']+d for d in '123678'}&{q(h) for h in hist+[cur]}
    for arm in ARMS:
        assert load(o/(arm+'_audit.json'))==dict(updates=0,weight=m['models'][arm]['sha'])
        for view in VIEWS:
            file=p/(view+'.jsonl')
            assert sha(file)==m['files'][file.name]
            data=read(file);replies=read(o/(arm+'_'+view+'.jsonl'))
            assert read(o/(arm+'_pilot_'+view+'.jsonl'))==replies[:8]
            if joint:
                assert read(o/(arm+'_mix.jsonl'))[VIEWS.index(view)::4]==replies
                assert [int(i) for i in re.findall('^'+arm+r'_mix (\d+) 560 ',log,re.M)]==list(range(8,561,8))
                assert read(o/(arm+'_control_'+view+'.jsonl'))==[y for t,y in zip(rows,replies) if t['already_empty']]
            else:assert [int(i) for i in re.findall('^'+arm+'_'+view+r' (\d+) 140 ',log,re.M)]==list(range(8,140,8))+[140]
            for t,x,r,w in zip(rows,data,replies,dev,strict=True):
                num=t['stem']+view[-1]
                assert transform(w,num,view.startswith('empty'),blank,tok)==x
                assert x['prompt']==r['prompt'] and x['id']==r['id'] and x['prediction']==r['prediction']
                assert tok.decode(r['tokens'])==r['content'] and len(r['tokens'])<=16
                t.setdefault(arm,{})[view]=readout(x,r,num,t['stem']+('7' if num.endswith('2') else '2'))
    failures=[]
    for t in rows:
        if t['already_empty']:
            for arm in ARMS:
                for k in '27':
                    if t[arm]['empty'+k]!=t[arm]['visible'+k]:
                        failures.append([t['number'],arm,k])
    save(out/'controls.json',dict(n=16,identical=16-len(failures),mismatches=failures,paired=joint))
    if joint:assert not failures
    else:assert sorted(failures)==[[21,'uniform','7'],[116,'fixed','2'],[116,'uniform','2']]
    write(out/'paired.jsonl',rows)
    report={}
    for key,g in [('all',rows),('text',[v for v in rows if not v['image']]),('image',[v for v in rows if v['image']]),
                  ('real_empty',[v for v in rows if v['already_empty']]),('nonempty',[v for v in rows if not v['already_empty']])]:
        d=report[key]=summarize(g)
        print(key,len(g),[[d[a][k]['adjacent'],d[a][k]['other'],d[a][k]['both']] for a in ARMS for k in ('visible','empty')],round(d['amplification']['mean'],4))
    save(out/'results.json',report)
    save(out/'done.json',dict(source=sha(o/'done.json'),api=0,code=sha(Path(__file__)),hashes={a.name:sha(a) for a in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
