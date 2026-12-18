"""Predeclared whole-reply comparisons. No resampling of missing replies."""
from .pack import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.analysis import paired,holm
from ..tutor_admit.explicit import status
from ..tutor_admit.lesson import page,card,context,paragraph
from html import escape
def stem(t):
    return re.sub(r'[\s$]+','',elements(t)[0].split('知识点:')[0].split(']',1)[1])
def effects(d):
    return dict(interaction=d['record_skill']-d['skill']-d['record']+d['plain'],
                extra=d['record_skill']-d['record_base'],vs_plain=d['record_skill']-d['plain'],
                vs_record=d['record_skill']-d['record'],vs_skill=d['record_skill']-d['skill'],
                solo=d['skill']-d['base'],simple=d['record']-d['plain'],
                generic=d['record_base']-d['base']-d['record']+d['plain'])
def gate(tab):
    v=tab['record_skill'];g={}
    for k in ['plain','record_base']:
        x=tab[k]
        g[k]=dict(target=v['target']>=x['target']+3,ok=v['ok']>=x['ok'],
            known=min(x['n']-x['unclear'],v['n']-v['unclear'])>=28,
            **{f:v[f]<=x[f] for f in ('assume','math','direct')})
    return dict(tests=g,passed=all(all(u.values()) for u in g.values()))
def report(o,stage,dk):
    b=o.parent;ts=cohort()
    assert ts==rows(b/stage/'people.jsonl')
    by=labels(o,stage,dk)
    assert len(by)==360
    report={}
    for net in MODELS:
        data={(t['i'],k):by[t['i'],net+'_'+k] for t in ts for k in PHASES}
        tab=stats(data)
        for t in ts:
            i=t['i']
            for k in PHASES:
                x=data[i,k];x['same']=status(t,x['text'])
                x['target']=bool(x['ok'] and x['use'] and x['same'])
                add(o/'detail.jsonl',dict(x,clean=t['clean'],stem=stem(t)))
        for k in PHASES:
            tab[k].update({m:sum(data[t['i'],k][m] for t in ts) for m in ['same','target']})
        print(net,'target ok use math history assume direct missing unclear limit')
        for k in PHASES:print(k,*[tab[k][f] for f in 'target ok use math history assume direct missing unclear limit'.split()])
        results={}
        for sub,people in [('all',ts),('known',[t for t in ts if all(not data[t['i'],k]['unclear'] for k in PHASES)]),
                           ('clean',[t for t in ts if t['clean']]),('stem',ts)]:
            block={}
            for field in (['target','ok','math','assume','direct','history','use'] if sub=='all' else ['target']):
                ds={};counts=Counter()
                for t in people:
                    values={k:int(data[t['i'],k][field]) for k in PHASES}
                    counts.update(values)
                    for key,val in effects(values).items():
                        ds.setdefault(key,[]).append((stem(t) if sub=='stem' else facts(t)[0],val))
                block[field]=dict(counts=counts,tests={k:paired(v) for k,v in ds.items()})
            results[sub]=block
        main=results['all']['target']['tests']
        adj=holm({k:main[k]['p'] for k in ['interaction','extra']})
        report[net]=dict(table=tab,gate=gate(tab),subgroups=results,holm=adj)
        print('gate',gate(tab),'adjusted',adj)
    write(o/'report.json',dict(models=report,primary='parent',digest=digest(o/'detail.jsonl'),plan=digest(b/'预注册.md')))
def viewer(o,src,inp):
    b=o.parent;o.mkdir()
    assert read(b/src/'report.json')['digest']==digest(b/src/'detail.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'detail.jsonl')}
    tails={x['i']:x for x in rows(b/inp/'frozen.jsonl')}
    titles=dict(plain='原始输入',record='再给一次旧题',base='通用第一步',record_base='旧题与通用第一步',skill='经验指导的第一步',record_skill='旧题与经验指导的第一步')
    panels=[]
    for t in cohort():
        i=t['i'];z=tails[i];a=z['parts']
        tags=['clean'] if z['clean'] else []
        y=by[i,'parent_record_skill'];v=by[i,'parent_record_base']
        if y['target']!=v['target']:tags.append('gain' if y['target'] else 'lose')
        if y['math']!=v['math']:tags.append('math')
        html=context(elements(t))+'<div class="sheet"><div class="cap">额外信息 · 原始输入已含全部可见历史</div>'+paragraph(a['record'].strip()+'\n通用'+a['base'].replace('\n','')+'\n经验'+a['skill'].replace('\n',''))+'</div>'
        for net,title in [('parent','父代'),('live','已训练三轮的候选模型')]:
            html+='<h2>'+title+'</h2>'
            for k in ['record_base','record_skill','plain','record','base','skill']:
                x=by[i,net+'_'+k]
                label='通过' if x['target'] else ('缺判' if x['unclear'] else ('整稿合格，未通过联合检查' if x['ok'] else '未通过'))
                html+=card(titles[k],x['text'],x['code']+' · '+x['reason']+' · 同句正误'+('命中' if x['same'] else '未命中'),label)
        panels.append(dict(title=f"训练序号 {i}　题 {z['qid']}",filter=tags,html=html))
    page(o,'教学原稿.html','引用旧题能帮助老师教新题吗','30 人 · 两份固定权重 · 每人 12 份原稿。筛选比较父代同时给旧题时，经验备课相对通用备课的变化。通过要求整稿合格、具体联系旧题、同句题号与正误匹配。',panels,
         dict(gain='变为通过',lose='变为不通过',math='数学错误判定变化',clean='与示范可见题也互斥'))
if __name__=='__main__':{'report':report,'viewer':viewer}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
