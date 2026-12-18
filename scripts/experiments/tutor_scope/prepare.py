"""Create a deduplicated, locked candidate panel locally. Does not load credentials."""
from pathlib import Path
import sys
from statistics import median
from .pack import ROOT,load,rows,write,dump,digest,salt
from .fit import SEEDS
from ..tutor_handoff.prepare import BUNDLE,code
def run(out):
    out.mkdir();root=out.parent
    s=ROOT/'tutor_switch_20261216_r1'
    config=ROOT/'tutor_patch_20261216_r1/prep01/config.json'
    cfg=load(config)
    grader=BUNDLE/'upstream/compute_ai_tutor_eval_metrics.py'
    assert cfg['scorer']==digest(grader) and cfg['gold']==digest(BUNDLE/'gold.jsonl')
    orig=s/'score02/six.jsonl';check=s/'fit02/six.jsonl'
    assert digest(orig)==load(s/'score02/metrics.json')['sources'][str(orig)]
    assert digest(check)==load(s/'fit02/done.json')['hashes'][check.name]
    tr=root/'transfer01';risk=root/'score01/metrics.json'
    assert all(digest(tr/k)==v for k,v in load(tr/'done.json')['hashes'].items())
    seq=[rows(t) for t in (orig,check,tr/'base_raw.jsonl',tr/'base.jsonl')]
    recent=load(risk)['possible_recency']
    plan=[];texts={}
    for old,tag,d,p in zip(*seq,strict=True):
        i=d['i']
        assert old['id']==tag['id']==d['id']==p['id']==cfg['ids'][i-1]
        if tag['flags'][0]['ok'] and i not in recent:continue
        cuts={'early':p['pick']['early']}
        for mode in ['peer','frozen','plain','random']:
            cuts[mode]=median([p['pick'][f'{mode}_{seed}_3'] for seed in SEEDS])
        variants={'original':d['text']}
        variants.update({k:p['answers'][str(j)] for k,j in cuts.items()})
        variants['neutral']=variants['early']
        if cuts['early']:
            variants['neutral']='我们先看这道题。\n'+''.join(d['c'][cuts['early']:])
            assert variants['neutral'].split('\n',1)[1]==variants['early'].split('\n',1)[1]
        actions={}
        assert old['score']['uniform']
        for k,t in variants.items():
            h=code(d['id'],t);actions[k]=h
            value=old['score']['uniform'] if t==d['text'] else None
            e=dict(id=d['id'],i=i,hash=h,content=t,score=value)
            assert texts.setdefault(h,e)==e
        plan.append(dict(i=i,q=d['q'],actions=actions,cuts=cuts,time=i in recent,old_check=tag['flags'][0]))
    write(out/'plan.jsonl',plan)
    write(out/'texts.jsonl',sorted(texts.values(),key=lambda x:salt(1216,x['hash'])))
    dump(out/'config.json',cfg)
    files=[Path(__file__),root/'教学约定.md',tr/'done.json',orig,check,risk,config,grader,BUNDLE/'gold.jsonl',*out.iterdir()]
    info=dict(people=len(plan),questions=len({x['q'] for x in plan}),n=len(texts),new=sum(x['score'] is None for x in texts.values()),
              hashes={str(f):digest(f) for f in files})
    dump(out/'manifest.json',info)
    print(info['people'],info['questions'],info['n'],info['new'],digest(out/'manifest.json'))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
