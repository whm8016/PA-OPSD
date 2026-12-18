"""Study a content-defined operation sample across the entire static catalogue."""
from common import *
from collections import Counter
FAMILIES=['盈亏问题','和差倍问题 > 差倍','和差倍问题 > 和倍','年龄问题','余数问题']
def scope(paths):
    return [t for t in FAMILIES if any(t in p for p in paths)]
def body(rec):
    x=rec['stem']+' '+str(rec['options'] if rec['options'] else '')
    x=re.sub(r'question_\d+-image_\d+',' [图] ',x.replace('$',''))
    return re.sub(r'\s+',' ',x).strip()
def run(out):
    path=BASE/'routes01/items.jsonl'
    checkfile(path,read(source('lock01')/'inputs.json')[str(path.relative_to(ROOT))])
    sign(out,[path,DOC/'迁移与换队列约定.md'])
    selected=[]
    for rec in rows(path):
        q=rec['q']
        tags=scope(rec['paths'])
        if not tags:continue
        family=FAMILIES.index(tags[0])
        selected.append(dict(q=q,block=family,scope=tags,text=body(rec),image=rec['image'],kind=rec['kind'],
                            sha256=hashlib.sha256(body(rec).encode('utf8')).hexdigest()))
    selected.sort(key=lambda m:(m['block'],int(m['q'])))
    lines(out/'samples.jsonl',selected)
    s=dict(n=len(selected),counts=Counter(x['block'] for x in selected),image=sum(z['image'] for z in selected),paths=FAMILIES)
    save(out/'summary.json',s);print(s)
