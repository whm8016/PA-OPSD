"""Offline audit viewer for the 280 public current questions. No labels, student hashes or network."""
import json
from collections import Counter
from .io import sha,write,use,read,lines,rows
from .clock_features import history
from .stream import full_data
from . import DIR,ROOT

NAMES=['leaf','overlap','math']
LEVELS=['total','diagnosis','features']
def run(out,verified):
    checks=read(use(verified,'checks.json'))
    cases=rows(use(verified,'samples.jsonl'))
    ev,y,people,it,_=full_data(True)
    old=rows(use('clock01','samples.jsonl'))
    bodies={};export=[]
    def item(q):
        if q not in bodies:
            w=it[q]
            bodies[q]=dict(q=q,t=w['body'],leaf=w['tags'][-1])
        return q
    for r in cases:
        u=r['u'];q=r['q'];target=people[u-1];seq=ev[(u-1)*199:u*199]
        assert q==target['current'] and r['when']==target['time']
        h,c=old[u-1]['views']['E']
        assert tuple(history(target,seq,it,y,'E'))==(h,c)
        obj=dict(u=u,q=item(q),label=r['pred'],fixed=r['fixed'],h=[h[3],h[4],h[7],h[8]])
        for name in NAMES:
            s=r[name];a=s['old'];b=s['past'];true=s['value']
            assert ''.join(str(y[i]) for i in a)==true
            def batch(i):
                return [e for e in seq if e['t']==ev[i]['t']]
            def fact(i):
                z=batch(i)
                return dict(q=item(ev[i]['q']),y=y[i],n=len(z),k=sum(y[j['i']] for j in z))
            block=dict(old=[fact(i) for i in a],value=true)
            assert [v['q'] for v in block['old']]==b
            for level in LEVELS:
                z=s[level]
                entry=dict(options=sorted(z['mass']))
                if z['ambiguous']:
                    changes=s['tag_swap'][0] if s['tag_swap'] else z['switched']
                    shadow={e['i']:int(y[e['i']])^int(e['i'] in changes) for e in seq}
                    new=''.join(str(shadow[i]) for i in a)
                    assert new in entry['options'] and new!=true
                    for i in changes:
                        assert ev[i]['t']<r['when'] and ev[i]['u']==r['u']
                        assert sum(shadow[e['i']] for e in batch(i))==sum(y[e['i']] for e in batch(i))
                    hist,core=history(target,seq,it,shadow,'E')
                    if s['tag_swap'] or level=='features':assert [h,c]==[hist,core]
                    if not s['tag_swap']:assert [hist[4],hist[7],hist[8]]==z['newstate']
                    value=r['pred'] if s['tag_swap'] else z['newlabel']
                    if level!='total':assert value==r['pred']
                    entry.update(alt=new,flips=[fact(i) for i in changes],same=bool(s['tag_swap']),
                            h=[hist[3],hist[4],hist[7],hist[8]],label=value)
                block[level]=entry
            obj[name]=block
        export.append(obj)
    assert len(export)==280 and export[193]['math']['features']['alt']=='01'
    data=dict(cases=export,items=bodies,stats=checks['metrics']['all'])
    markup=(DIR/'casebook.html').read_text('utf8')
    assert markup.count('@@AUDIT@@')==1
    raw=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<',chr(92)+'u003c')
    assert '"id":' not in raw and '||' not in raw
    html=markup.replace('@@AUDIT@@',raw)
    path=out/'evidence.html'
    path.write_text(html,encoding='utf8',newline='\n')
    lines(out/'samples.jsonl',export)
    write(out/'checks.json',dict(html=sha(path),template=sha(DIR/'casebook.html'),source=sha(use(verified,'samples.jsonl')),
        n=len(export),questions=len(bodies),api=0))
    print(path.stat().st_size,len(export),len(bodies))
