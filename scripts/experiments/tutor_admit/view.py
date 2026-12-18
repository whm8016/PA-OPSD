from .plan import *
import json,html
from collections import defaultdict
def render(o,source,alternate='-',people='fit02_in/plain.jsonl'):
    o.mkdir();b=o.parent
    xs=rows(b/source/'items.jsonl')
    ys=rows(b/alternate/'items.jsonl') if alternate!='-' else []
    other={(x['i'],x['name']):x for x in ys}
    data={}
    labels={'plain':'原始','rule':'通用要求','action':'具体操作','positive':'只给正例','block':'先负后正','pair':'逐人配对',
            'live_plain':'导师原稿','live_generic':'导师通用要求','live_skill':'导师加经验','base_plain':'基座原稿','base_generic':'基座通用要求','base_skill':'基座加经验',
            'parent':'父代','once':'普通训练','fixed':'冻结分配','live':'逐轮更新','perm':'错位分配'}
    for x in xs:data.setdefault(x['i'],{})[x['name']]=x
    names=list(next(iter(data.values())))
    cards=[]
    for t in rows(b/people):
        if t['i'] not in data:continue
        def show(v):
            return dict(c=v['code'],reason=v['reason'],ok=v['ok'])
        entries=[]
        for name in names:
            x=data[t['i']][name];judge=other.get((t['i'],name))
            if judge:assert x['text']==judge['text']
            entries.append(dict(name=labels.get(name,name),source=name,text=x['text'],a=show(x),d=show(judge) if judge else None,limit=x['limit']))
        u=elements(t);cards.append(dict(i=t['i'],q=q(u[0]),current=u[0],old=u[1:],items=entries))
    assert len(cards)==len(data)
    doc=(HERE/'view.html').read_text('utf8').replace('@@CASES@@',json.dumps(cards,ensure_ascii=False).replace('<','\\u003c')).replace('@@TYPE@@','训练池 · 六组提示' if len(names)==6 else '固定开发 · 去除辅助')
    (o/'原稿对照.html').write_text(doc,encoding='utf8')
    write(o/'manifest.json',dict(n=len(data),arms=names,items=len(xs),sha=digest(o/'原稿对照.html')))
if __name__=='__main__':render(Path(sys.argv[1]),*sys.argv[2:])
