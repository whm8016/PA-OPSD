"""Analyze plan availability separately from use and from teaching quality."""
from .evaluate import *
from ..tutor_admit.lesson import paragraph
from ..tutor_repair.task import REF as id_re
def inspect(o):
    b=o.parent;o.mkdir()
    ts=panel()
    learners={k:rows(b/'fit01/result'/(k+'.jsonl')) for k in ARMS}
    extra,missing=tails(b,'apply01')
    info={};panels=[];data={}
    for tag,which in [('apply01',''),('index01','_id')]:
        d=b/tag
        for z,u in zip(rows(d/'jobs.jsonl'),rows(d/'answers.jsonl'),strict=True):
            key=(z['i'],z['arm']+which)
            v=(unpack(u['value'],z) if which else u['value']) if u['ok'] else None
            info[key]=v
    assert len(info)==144
    for j,t in enumerate(ts):
        i=t['i'];html=context(elements(t))+'<section>';filt=[]
        for k in ARMS[5:]:
            v=info[i,k];x=learners[k][j];assert x['id']==t['id']
            y=x['content'];ids=set(id_re.findall(y))
            r=dict(i=i,name=k,q=facts(t)[0],given=v is not None,
                mentions=bool(v and v['old'] in ids),old_fragment=bool(v and v['past'] in y),
                new_fragment=bool(v and v['now'] in y),tokens=len(x['tokens']))
            assert r['given']==([i,k] not in missing)
            data[i,k]=r;add(o/'items.jsonl',r)
            if not v:filt.append('fallback')
            if v and not r['mentions']:filt.append('switch')
            html+=card(NAMES[k],extra[i][k]+'\n\n导师原稿\n'+y,'备课未过校验，按预案退回通用要求' if not v else ('出现指定旧题编号' if r['mentions'] else '未出现指定旧题编号'))
        panels.append(dict(title=f'训练池 {i}　·　当前题 {facts(t)[0]}',filter=filt,html=html+'</section>'))
    page(o,'备课和实际回复.html','导师用到了备课中选的旧题吗？','上半段为教师得到的补充信息，下半段为其实际生成。出现题号只说明提及，不代表解释正确。',panels,{'fallback':'至少一组备课失败','switch':'至少一组未提指定题号'})
    totals={}
    for k in ARMS[5:]:
        totals[k]=dict(sum((Counter(data[t['i'],k][f] and [f] or []) for f in ['given','mentions','old_fragment','new_fragment'] for t in ts), Counter()))
        print(k,totals[k])
    pairs={}
    for k in ['plan','cold','hot']:
        pairs[k]=paired([(facts(t)[0],int(data[t['i'],k+'_id']['given'])-int(data[t['i'],k]['given'])) for t in ts])
    write(o/'summary.json',dict(totals=totals,pairs=pairs,sha=digest(o/'items.jsonl')))
def restricted(o):
    b=o.parent;o.mkdir()
    by={(x['i'],x['name']):x for x in rows(b/'report01/paired.jsonl')}
    when={(x['i'],x['name']):x for x in rows(b/'exposure01/items.jsonl')}
    results={}
    for suf in ['','_id']:
        ks=[a+suf for a in ['plan','cold','hot']]
        ids=[t['i'] for t in panel() if all(when[t['i'],k]['given'] for k in ks)]
        stats={k:{f:sum(by[i,k][f] for i in ids) for f in ['target','ok','assume','history','math','direct','unclear']} for k in ks}
        results['id' if suf else 'quote']=dict(n=len(ids),ids=ids,table=stats)
        print(len(ids),stats)
    write(o/'diagnostic.json',results)
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]))
