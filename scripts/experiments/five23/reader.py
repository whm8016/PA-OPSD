"""Make a local, self-contained reader. Only visible inputs, no learner identifiers."""
import sys,json
from .baselines import *
from ..dk_teacher128 import card

def build(tag,*extras):
    target=R/tag
    target.mkdir()
    dev=rows(A/'first_fit01/payload/dev.jsonl')
    meta=read(R/'paired01/verified.json')
    assert sha(R/'paired01/paired.jsonl')==meta['sha']
    records=rows(R/'paired01/paired.jsonl')
    names=dict(sft='420 SFT 起点',b1='原方案 B1',demo='A 完整示范',first='B 首错纠正',kl='D 在线纯 KL',ce='在线纠正 CE',mix='在线各半')
    paths={k:j for k,(j,_) in SOURCES.items()}
    for extra in extras:
        k=extra.split('_')[0]
        assert k in ('blend','local') and read(R/extra/'verified.json')['dev']==140
        paths[k]=R/extra
        names[k]='C 两种 CE' if k=='blend' else 'E 两种 CE 与局部 KL'
    ans={k:rows(j/'result/responses.jsonl') for k,j in paths.items()}
    results=[]
    for i,(d,r) in enumerate(zip(dev,records,strict=True)):
        row=dict(i=i+1,q=header(d),history=card(d)['可引用历史'],data={})
        for key,items in ans.items():
            a=items[i]
            assert a['id']==d['id']==r['id'] and a['prompt']==ans['sft'][i]['prompt']
            z=r['arms'].get(key)
            scores=[z['scores'][k+'_score'] for k in ('history','strategy','coherence','comprehension')] if z else []
            row['data'][key]=dict(reply=a['content'],scores=scores,mark=('有数学或条件错误' if z['error'] else '有可行一步' if z['advance'] else '其他') if z and r['text'] else '—')
        results.append(row)
    template=(S/'reader.html').read_text('utf8')
    if 'blend' in paths and 'local' in paths and (R/'pairedE01/verified.json').exists():
        pairs=R/'pairedE01/pairs.jsonl'
        assert sha(pairs)==read(pairs.parent/'verified.json')['sha']
        for key in ('blend','local'):
            assert sha(paths[key]/'result/responses.jsonl')==read(R/(key+'_fit01/verified.json'))['text_sha']
        for r,item in zip(results,rows(pairs),strict=True):
            assert item['i']==r['i']
            for key,code in zip(('blend','local'),item['marks'],strict=True):
                r['data'][key]['mark']=dict(R='关系错误',C='条件错误',A='算术错误',O='其他错误',P='有可行一步',D='直接给答案',U='未决',X='含图，未作文字题判读')[code]
        template=template.replace("el('left').value='sft';el('right').value='first';","el('left').value='blend';el('right').value='local';")
        template=template.replace('</nav>','<button data-i="35">画片 · 35</button><button data-i="93">旧题误引 · 93</button></nav>')
    data=json.dumps([names,results],ensure_ascii=False).replace('<',r'\u003c')
    out=target/'逐题对照.html'
    out.write_text(template.replace('/*DATA*/',data),'utf8')
    dump(target/'verified.json',dict(html=sha(out),n=len(results),sources={k:sha(j/'result/responses.jsonl') for k,j in paths.items()},api=0))
if __name__=='__main__':build(*sys.argv[1:])
