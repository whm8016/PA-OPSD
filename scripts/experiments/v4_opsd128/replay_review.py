"""Blind check of event identity in the first actual polarity prefix in the E training trajectory."""
import sys, random, re
from pathlib import Path
from .train import read,rows,sha,dump
from .polarity import compact,card
from ..sft_foundation23.common import engine


def prepare(out):
    root=out.parent
    raw=root/'E_full01_gpu/result/rollouts.jsonl'
    fit=root/'materials03/fit.jsonl'
    assert sha(raw)==read(root/'E_full01/verified.json')['artifacts']['rollouts.jsonl']
    assert sha(fit)==read(fit.parent/'manifest.json')['fit']
    panel=rows(fit)
    traj=rows(raw)
    assert len(panel)==len(traj)==128
    tok=engine()
    mapping=[]
    for i,(p,r) in enumerate(zip(panel,traj,strict=True),1):
        assert p['id']==r['id'] and r['i']==i-1
        v=r['tokens']
        assert tok.decode(v,skip_special_tokens=True)==r['response']
        j=next((n for n,t in enumerate(v) if t in (32664,28726)
           and tok.decode(v[:n],skip_special_tokens=True).endswith(('做','答','算'))),None)
        tag=tok.decode(v[:j+1],skip_special_tokens=True)[-2:] if j is not None else '-'
        mapping.append(dict(i=i,id=p['id'],history=card(p),response=compact(r['response']),position=j,
                            tag=tag,token=v[j] if j is not None else None,n=len(v)))
    assert len({x['id'] for x in mapping})==128
    files={}
    for reviewer in (1,2):
        group=out/str(reviewer)
        group.mkdir()
        order=list(range(128))
        random.SystemRandom().shuffle(order)
        displays=[]
        for serial,index in enumerate(order,1):
            item=mapping[index]
            item['label'+str(reviewer)]=f'{serial:03d}'
            history=[str(j)+' '+q[-2:]+' '+compact(q.split('知识点:')[0]) for j,q in enumerate(item['history'],1)]
            displays.append('\n'.join(['# '+item['label'+str(reviewer)]+' 核对词 '+item['tag'],*history,
                    '回复 '+item['response']]))
        for idx in range(0,128,8):
            file=group/f'view_{idx//8+1:02d}.txt'
            file.write_text('\n\n'.join(displays[idx:idx+8]),'utf8')
            files[file.as_posix()]=sha(file)
    dump(out/'mapping.json',mapping)
    files.update({p.as_posix():sha(p) for p in (raw,fit,out/'mapping.json')})
    stats=dict(n=len(mapping),matched=sum(x['position'] is not None for x in mapping),calls=0)
    dump(out/'plan.json',dict(**stats,files=files,entry=sha(Path(__file__))))
    print(stats)


def collect(out,name):
    d=out.parent/name
    cfg=read(d/'plan.json')
    assert all(sha(Path(k))==v for k,v in cfg['files'].items())
    mapping=read(d/'mapping.json')
    results={}
    for reviewer in (1,2):
        f=d/str(reviewer)/'verdict.tsv'
        results[f.as_posix()]=sha(f)
        keys={x['label'+str(reviewer)]:x for x in mapping}
        for row in f.read_text('utf-8-sig').splitlines():
            label,category,loc,phrase=row.split('\t')
            x=keys.pop(label.zfill(3))
            assert category in {'W','R','T','F','U','N'},row
            if category=='N': assert loc==phrase=='-',row
            else:
                assert x['position'] is not None and x['tag'] in phrase and phrase in x['response'],(row,x['tag'],x['response'])
                if category in 'WRTF':
                    assert 1<=int(loc)<=len(x['history']),row
                    old=x['history'][int(loc)-1]
                    assert old.endswith('错误' if category in 'WF' else '正确'),row
                    assert x['tag'][-1]==('对' if category in 'WT' else '错'),row
            x['judge'+str(reviewer)]=dict(category=category,loc=loc,phrase=phrase)
        assert not keys
    conflicts=[]
    for x in mapping:
        a=x['judge1'];b=x['judge2']
        agree=a['category']==b['category'] and a['loc']==b['loc']
        x['agree']=agree
        if not agree:conflicts.append(x['i'])
    dump(out/'checks.json',mapping)
    stats=dict(n=128,disagree=conflicts,inputs=results,checks=sha(out/'checks.json'),api=0,entry=sha(Path(__file__)))
    dump(out/'verified.json',stats)
    print(stats)


if __name__=='__main__':
    {'prepare':prepare,'collect':collect}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
