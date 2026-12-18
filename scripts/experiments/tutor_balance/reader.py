"""Compare stored training experience with actual later replies. No prompt rewriting."""
from .report import NAMES,context,card,page,elements
from .verify import Path,read,rows,digest
import sys

def build(o):
    b=o.parent
    panels=[]
    train=rows(b/'panel01/fit.jsonl')
    for t in train:
        i=t['i']
        tags=[]
        html=context(elements(t))+'<section>'+card('原好稿',t['texts'][0],t['review'][0]['reason'])+card('原错稿',t['texts'][1],t['review'][1]['reason'])+'</section><section>'
        for r in (1,2):
            a=read(b/f'fit01/review{r}.json')
            use=next(e['use'] for e in a['events'] if e['i']==i)
            if use:tags.append('r'+str(r))
            reply=next(v for v in rows(b/f'fit01/new{r}.jsonl') if v['i']==i)
            y=a['labels'][str(i)]
            html+=card(f'第 {r} 轮更新后',reply['content'],y['reason'] if y else '缺分', '换入下一轮' if use else '保留原有负稿')
        text=next(v['content'] for v in rows(b/'correct02/new2.jsonl') if v['i']==i)
        html+='</section>'+card('补充分支第二轮',text,read(b/'补充原文核对.json')['observations'][str(i)])
        panels.append(dict(title=f"训练 {i}　题 {t['q']}",filter=tags,html=html))
    o.mkdir()
    page(o,'每轮错稿.html','7B 导师下一轮实际学了哪份错稿？','候选回复均保留原文。训练仅对两稿分歧之后给偏好监督。314 号第一次反馈漏判混合错误，另做了补充复测。',panels,dict(r1='第一轮后换稿',r2='第二轮后换稿'))
    panels=[]
    scores={}
    for f in ['report01','extra01']:
        assert digest(b/f/'all.jsonl')==read(b/f/('summary.json' if f=='report01' else 'result.json'))['sha']
        for x in rows(b/f/'all.jsonl'):scores[x['i'],x['name']]=x
    for t in rows(b/'panel01/eval.jsonl'):
        i=t['i'];html=context(elements(t))+'<section>'
        for k in ('live','corrected'):
            v=scores[i,k]
            html+=card(NAMES.get(k,'经复核再训练'),v['text'],v['reason'],v['code'])
        tags=['diff'] if scores[i,'live']['text']!=scores[i,'corrected']['text'] else []
        panels.append(dict(title=f"验证 {i}　题 {scores[i,'live']['q']}",filter=tags,html=html+'</section>'))
    page(o,'复测.html','排除混合错误后，两次辅导有何变化？','同一首轮权重再训练两步。后续原稿也可能变化。O 是整稿通过，O+ 是被判有具体联系。',panels,dict(diff='两稿不同'))

if __name__=='__main__':build(Path(sys.argv[1]))
