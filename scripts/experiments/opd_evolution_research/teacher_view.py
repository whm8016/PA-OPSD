"""Local evidence reader. Includes no user handles, prompt identifiers or live requests."""
from .common import *
from collections import defaultdict,Counter
def run(out):
    bank={t['idx']:t for t in rows(use('bank02','observations.jsonl'))}
    ranking={(v['idx'],v['k']):v for v in rows(use('main01','samples.jsonl')) if v['k']!='empty'}
    items=defaultdict(dict)
    for kind,stage in [('raw','free_facts02'),('turn','turn_facts01'),('begin','long_facts01'),('base','base_facts01')]:
        for v in rows(use(stage,'samples.jsonl')):
            i=v['idx'];k=v['k'];a=v['arm'];assert a in 'PNM'
            obj=bank[i];ver=obj['annotation']
            dest=items[kind,i,k]
            if not dest:
                dest.update(kind=kind,q=v['q'],i=i,u=v['u'],k=k,stem=obj['question'],given=obj['prefixes'][k]['text'],
                           note=ver['note'],right=ver['valid'],wrong=ver['invalid'],check=ver['witness'],
                           historical=json.loads(obj['public'][1]['content'].split('\n学情记录\n')[1].split('\n预测诊断：')[0])['可引用历史'],
                           form=ranking.get((i,k)),arms={})
            dest['arms'][a]={f:v[f] for f in ['tag','why','text','ended','empty','ok','error','answer','retract','uncertain']}
    data=list(items.values())
    assert len(data)==256 and all(set(x['arms'])==set('PNM') for x in data)
    assert sum(len(x['arms']) for x in data)==768
    data.sort(key=lambda x:(x['q']!='1118',int(x['q']),x['u']))
    lines(out/'samples.jsonl',data)
    html=(DIR/'cases.html').read_text('utf8')
    (out/'template.html').write_bytes((DIR/'cases.html').read_bytes())
    assert html.count('__EVIDENCE__')==1
    text=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e')
    result=html.replace('__EVIDENCE__',text)
    path=out/'教师原稿.html';path.write_text(result,'utf8',newline='\n')
    assert not any(z['id'] in result for z in bank.values())
    write(out/'info.json',dict(items=len(data),n=3*len(data),inputs=sha(DIR/'cases.html'),sha=sha(path),api=0,updates=0))
    print(Counter(x['kind'] for x in data))
