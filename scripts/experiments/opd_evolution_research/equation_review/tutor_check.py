"""Check every public token against the frozen deployment. Never write to historical prediction files."""
from .common import *
from . import tutor
from .ship import verify
from tokenizers import Tokenizer
from collections import defaultdict,Counter
def run(out,folder,ok=''):
    p,r,s,d=verify(folder)
    gate=read(use('reader_preflight02','verified.json'))
    assert d['api']==d['updates']==0 and d['adapter']==tutor.START
    assert d['replayed']==4 and s['transfer']==gate['plan']==sha(ROOT/tutor.PLAN)
    assert sha(p/'reader.tar')==gate['engine']
    v=read(r/'config.json')
    assert not v['training'] and v['adapter']==tutor.START and v['loaded']>0
    prev=tutor.originals()
    assert rows(r/'replay.jsonl')==[y for _,y in list(prev.values())[:4]]
    rows0,groups,arms,dummy=tutor.panel(s['readout'])
    assert len(rows0)==s['full'] and len(groups)==29*len(arms) and arms==s['arms']
    assert rows(use(folder,'groups.jsonl'))==groups and s['dummy']==dummy and d['width']==len(dummy['prompt'])
    tasks=rows0[:s['n']]
    assert rows(p/'tasks.jsonl')==tasks and len(tasks)==d['n']==s['n']
    emitted=rows(r/'samples.jsonl')
    assert len(emitted)==d['emitted']==4*((s['n']+2)//3)
    tok=Tokenizer.from_file(str(TOK))
    got={};pads=[]
    for j in range(0,len(tasks),3):
        g=tasks[j:j+3]
        i=(j//3)*4
        for x,y in zip(g+[dummy]*(4-len(g)),emitted[i:i+4],strict=True):
            assert x['id']==y['id'] and x['prediction']==y['prediction'] and x['prompt']==y['prompt']
            assert len(x['prompt'])<=d['width'] and 0<len(y['tokens'])<=192
            assert tok.decode(y['tokens'],skip_special_tokens=True)==y['content']
            assert not any(a in [151643,151645] for a in y['tokens'][:-1])
            if y['id']=='__padding__':pads.append(y)
            else:
                assert y['id'] not in got
                got[y['id']]=y
    assert len(got)==len(tasks)
    actual=[];equal=Counter()
    for x in groups:
        if x['slot'] not in got:continue
        y=got[x['slot']]
        u=x['u'];original=prev[u][1]
        if x['arm']=='original':assert original['prompt']==y['prompt']
        item=dict(**x,content=y['content'],tokens=y['tokens'],n=len(y['tokens']),
               stop=y['tokens'][-1] in (151643,151645),matches_old=y['tokens']==original['tokens'])
        equal[x['arm']]+=int(item['matches_old'])
        actual.append(item)
    lines(out/'samples.jsonl',actual)
    if s['mode']=='reader_full':
        pre=read(use(ok,'verified.json'))
        assert pre['readout']==s['readout'] and pre['code']==s['code']
        assert pre['passed'] and pre['mode']=='reader_smoke' and pre['n']==3
        assert rows(ROOT/pre['folder']/'result/samples.jsonl')==emitted[:4]
        assert len(actual)==len(arms)*29 and s['n']==s['full']
        assert len({x['u'] for x in actual})==29
    else:assert s['mode']=='reader_smoke' and s['n']==3
    receipt=dict(passed=True,mode=s['mode'],folder=folder,api=0,readout=s['readout'],adapter=tutor.START,
       n=s['n'],code=s['code'],width=d['width'],logical=len(actual),replay=4,full=s['full'],
       arms=arms,identical_to_old=equal,empty=sum(not x['content'] for x in actual),
       cut=sum(not x['stop'] for x in actual),control_variants=len({x['content'] for x in pads}))
    write(out/'verified.json',receipt)
    print('Reader technical check only:',s['mode'],s['n'],s['full'],len(actual),d['width'])
