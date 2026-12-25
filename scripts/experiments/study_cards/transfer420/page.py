import json,base64,re
from pathlib import Path
from .retrieve import HOME
def render(d,out,items,pairs,byrow):
    imgs={}
    for v in items.values():
        for name in v['images']:
            if name in imgs or not re.fullmatch(r'question_\d+-image_\d+',name):continue
            p=Path('data/xes3g5m/official/XES3G5M/metadata/images')/(name+'.png')
            if p.exists():imgs[name]='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
    data=dict(cases=[{k:v for k,v in x.items() if k!='sample_id'} for x in out],items=items,
              pairs={a+'_'+b:v for (a,b),v in pairs.items()},byrow=byrow,imgs=imgs)
    text=(HOME/'view.html').read_text(encoding='utf-8-sig').replace('/*DATA*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
    (d/'旧题匹配前后.html').write_text(text,encoding='utf8')
