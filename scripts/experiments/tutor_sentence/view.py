"""Build an offline audit of 7B generations and the weights used by each generation."""
from .panel import *
from html import escape
def view(o,train='train02',test='test01'):
    b=o.parent;d=b/train
    o.mkdir()
    ds={k:rows(b/'panel01'/(k+'.jsonl')) for k in ('fit','reserve')}
    fit={x['i']:x for x in rows(b/'build01/examples.jsonl')}
    tokens={(x['tag'],x['i']):x for x in rows(d/'tokens.jsonl')}
    marks={}
    for s in ['init01']+[train+'_grade_'+k for k in ['common1','live2','plain1','plain2','fixed2']]+[test,'grade_retain2','extra01']:
        for x in rows(b/(s+'_score')/'audit.jsonl'):marks[x['name'],x['i']]=x
    second={(x['k'],x['i']):x for x in rows(b/'second01/paired.jsonl')}
    data={}
    for group,ts in ds.items():
        visits=[]
        for t in ts:
            i=t['i'];prompt='\n'.join(x['content'] for x in t['public'])
            item=dict(i=i,stem=elements(t)[0],history=elements(t)[1:],full=prompt,versions=[])
            if group=='fit':
                item['segments']=fit[i]['segments']
                parts=[('更新前','parent','common1'),('第一轮后','common1','live2'),('第二轮后','live2','live')]
                item['controls']=[dict(arm=k,text=marks[k,i]['text'],code=marks[k,i]['code']) for k in ('fixed2','plain2','retain2')]
            else:parts=[('未更新','parent_replay',None),('普通监督','plain',None),('冻结反馈','fixed',None),('逐轮反馈','live',None),('追加复核','retain',None)]
            for title,src,dest in parts:
                x=marks[src,i];u=dict(title=title,text=x['text'],reason=x['reason'],code=x['code'],linked=x['linked'])
                if not dest:
                    note=second[src,i]
                    assert note['text']==x['text']
                    u['extra']=note['review']+'　'+note['why']
                if dest:
                    k=tokens[dest,i]
                    u['mass']=[round(100*m,1) for m in k['mass']]
                    u['labels']=len(k['labels'])
                    u['effective']=k['code']
                item['versions'].append(u)
            visits.append(item)
        data[group]=visits
    template=Path(__file__).with_name('cases.html').read_text('utf8')
    # No remote requests. All dataset strings are text nodes.
    out=o/'教学对照.html'
    out.write_text(template.replace('/*DATA*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')),'utf8')
    payload=json.loads(out.read_text('utf8').split('const data=')[1].split(';/*DONE*/')[0])
    assert payload==data
    write(o/'done.json',dict(size=out.stat().st_size,hash=digest(out),fit=len(data['fit']),reserve=len(data['reserve']),drafts=len(marks)))
if __name__=='__main__':view(Path(sys.argv[1]),*sys.argv[2:])
