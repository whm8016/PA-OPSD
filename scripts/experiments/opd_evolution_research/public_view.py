"""Standalone paired deployment evidence viewer. Raw texts stay local and are rendered as text nodes."""
from .common import *
from .matrix import views
from collections import Counter
def run(out,source,claims='none',structure='none',natural='none',content='none',past='none',praise='none'):
    data=read(use(source,'info.json'));release=read(use(data['readout'],'info.json'))['deploy']
    refs=read(use(release,'info.json'))['source']
    base=rows(use(refs,'samples.jsonl'))
    visible=rows(use(release,'samples.jsonl'))
    checks={x['q']:x for x in rows(use(release,'checks.jsonl'))}
    asserted={};structure_map={}
    if claims!='none':
        h=read(use(claims,'info.json'));assert h['source']==source and h['deploy']==release
        for v in rows(use(claims,'samples.jsonl')):
            key=(v['variant'],v['idx'])
            assert key not in asserted and v['unsupported']==int(bool(v['quote']))
            assert not v['quote'] or v['quote'] in ''.join(v['contents'].split())
            asserted[key]=v
    if structure!='none':
        st_info=read(use(structure,'info.json'));assert st_info['deploy']==release
        for z in rows(use(structure,'samples.jsonl')):
            if z['role']!='dev':continue
            i=z['idx']
            assert i not in structure_map and z['q']==base[i]['q'] and z['id']==base[i]['id'] and z['u']==base[i]['u']
            same=z['channels']['operation'];exact=z['channels']['same_condition_role']
            structure_map[i]=dict(coded=z['coded'],struct=z['struct'],matching=same['n'],
                shown=len(same['visible']),strict=exact['n'],shown_strict=len(exact['visible']))
        assert len(structure_map)==140
    grades={};review={};graded_people=set()
    if content!='none':
        authority=read(use(content,'verified.json'))
        assert authority['observations']==168 and authority['usage']['attempted']<=168
        assert authority['model']=='deepseek-v4-flash' and authority['api']==0
        for r in rows(use(content,'samples.jsonl')):
            k=(r['model'],r['index'])
            assert k not in grades and k[0].endswith('_42@J')
            assert k in asserted and r['id']==asserted[k]['id']
            assert r['input_hash']==asserted[k]['input_hash'] and r['body']==asserted[k]['contents']
            assert r['scores'] is None or all(1<=i<=5 for i in r['scores'].values())
            grades[k]=dict(scores=r['scores'],reason=r['reason'])
            graded_people.add(r['index'])
        assert len(grades)==168 and len(graded_people)==28
    if past!='none':
        a=read(use(past,'report.json'))['meta']
        assert a['release']==structure and a['api']==0
        for r in rows(use(past,'samples.jsonl')):
            k=(r['variant'],r['idx'])
            assert k not in review and k in asserted and r['id']==asserted[k]['id']
            assert all(r[f]==asserted[k][f] for f in ('q','quote','finished','error','image','history'))
            g=r['record']
            if g:
                assert g['excerpt'] in ''.join(asserted[k]['contents'].split())
                if r['checked'] or r['day_all']:
                    review[k]=dict(old=g['old'],excerpt=g['excerpt'],days=round(g['seconds_all']/86400,1),
                        flag=r['tag'],why=r['why'],day=r['day_all'])
    detail={}
    for row in rows(use(release,'public.jsonl')):
        i=row['idx'];v=visible[i];z=base[i];q=row['q']
        assert z['q']==v['q']==q and row['u']==z['u']
        p=views(row)
        d={a:x['messages'][1]['content'] for a,x in p.items() if a in 'RIHFAB'}
        st=d['H'].split('\n学情记录\n')[0].split('\n知识点: ')[0]
        text=checks.get(q)
        assert bool(text)!=bool(v['image'])
        detail[i]=dict(idx=i,selected=i in graded_people,q=q,u=z['u'],title=st,witness=text,
            old=v['visible_seen'],coded=bool(v['math']),structure=structure_map.get(i),gold=z['gold'],image=v['image'],
            aliases=row['aliases'],arms={},prompts={a:x['messages'] for a,x in p.items() if a in 'RIFHAB'})
    templates={}
    if praise!='none':
        c=read(use(praise,'info.json'))
        assert c['claims']==claims and c['api']==0 and c['public']==refs
        for t in rows(use(praise,'samples.jsonl')):
            if not t['praise']:continue
            k=(t['variant'],t['idx'])
            assert k in asserted and k not in templates
            assert t['hash']==hashstr(asserted[k]['contents'])
            assert t['old']['template'] in ''.join(asserted[k]['contents'].split())
            templates[k]=t['old']
    keys=Counter()
    for v in rows(use(source,'samples.jsonl')):
        k=v['variant'];i=v['idx'];x=detail[i]
        assert v['id']==base[i]['id'] and v['q']==x['q']
        key=v['field']
        fp=x['aliases']
        a=fp.get(key,key)
        if key=='X':a='A' if fp['J']=='B' else 'B'
        pub=x['prompts'][a]
        assert hashstr(json.dumps(prompt(pub)))==v['input_hash']
        assert k not in x['arms']
        x['arms'][k]={f:v[f] for f in ['tag','why','contents','ended','empty','finished','error','size','prediction','uncited','mastery','bracket']}|dict(public=a)
        claim=asserted.pop((k,i),None)
        if claim is not None:
            assert all(claim[f]==v[f] for f in ['id','contents','input_hash','finished','tag'])
            x['arms'][k].update(unsupported=claim['unsupported'],quote=claim['quote'])
        if (k,i) in grades:x['arms'][k]['grade']=grades.pop((k,i))
        if (k,i) in review:x['arms'][k]['past']=review.pop((k,i))
        if (k,i) in templates:x['arms'][k]['encouragement']=templates.pop((k,i))
        keys[k]+=1
    assert not asserted and not grades and not review and not templates
    assert len(detail)==140 and min(keys.values())==max(keys.values())==140
    records=list(detail.values());records.sort(key=lambda x:(x['image'],x['old'],int(x['q']),x['idx']))
    assert set(keys).issuperset({'fixed_42@H','live_42@H','ce_42@H'})
    lines(out/'samples.jsonl',records)
    natural_data=[]
    if natural!='none':
        q=read(use(natural,'info.json'));assert q['deploy']==release and q['release']==structure
        exposed={x['idx']:x for x in rows(use(natural,'exposure.jsonl'))}
        for z in rows(use(natural,'samples.jsonl')):
            if not z['comparable']:continue
            i,j=z['i'],z['j'];x,y=exposed[i],exposed[j]
            assert x['diag']==y['diag'] and x['action']==y['action'] and x['strategy']==y['strategy']
            assert x['q']==y['q']==z['q'] and z['same_stem'] and not z['same_public']
            for t in (x,y):
                a=detail[t['idx']]
                assert a['q']==t['q'] and a['aliases']['J']==t['action']
                assert t['J_hash']==hashstr(json.dumps(prompt(a['prompts'][t['action']])))
            natural_data.append(dict(i=i,j=j,q=z['q'],opp=z['opposite'],a=x['codes'],b=y['codes'],
                    route=x['action'],diag=x['diag'],n=[x['n'],y['n']],hit=[x['hit'],y['hit']]))
        assert len(natural_data)==10
    template=DIR/'public.html';(out/'template.html').write_bytes(template.read_bytes())
    html=template.read_text('utf8')
    assert html.count('__DATA__')==1
    t=json.dumps(dict(records=records,keys=list(keys),complete=data['complete'],natural=natural_data,paid=bool(graded_people),past=past!='none',praise=praise!='none'),ensure_ascii=False,separators=(',',':'))
    src=html.replace('__DATA__',t.replace('<','\\u003c').replace('>','\\u003e'))
    assert not any(x['id'] in src for x in base)
    f=out/'新题对照.html';f.write_text(src,'utf8',newline='\n')
    write(out/'info.json',dict(source=source,claims=claims,structure=structure,natural=natural,content=content,past=past,praise=praise,sha=sha(f),arms=dict(keys),checked=data['complete'],api=0,updates=0))
    print(len(keys),len(records),len(t))
