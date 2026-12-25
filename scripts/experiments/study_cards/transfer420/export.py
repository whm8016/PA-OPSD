"""Compact reviewed relation list. Excludes partial/rejected pairs, retains wrong-only matches."""
from .retrieve import read,save,sha,OUT
from .build import csvout
from collections import defaultdict,Counter
import sys,csv,shutil
def export(d,dest):
    w=d/'teacher_only'
    items={z['q']:z for z in read(w/'items.jsonl')}
    evidence=defaultdict(list); selected=defaultdict(list)
    for z in read(w/'evidence.jsonl'):
        if z['use']=='可选':evidence[z['old'],z['current']].append(z['row'])
    for x in read(w/'train420.jsonl'):
        if x['selected']:selected[x['selected'],x['current']].append(x['row'])
    out=[]
    def join(ids):return ' '.join(map(str,ids))
    for z in read(w/'pairs.jsonl'):
        a,b=z['old'],z['current'];k=a,b
        if z['kind'] not in ('同构','变式'):continue
        assert set(selected[k])<=set(evidence[k])<=set(z['rows'])
        out.append([b,a,z['kind'],z['shared'],z['delta'],z['current_form'],z['old_form'],z['previous'],
                    join(z['rows']),join(evidence[k]),join(selected[k]),'有图' if items[a]['images'] or items[b]['images'] else '',
                    items[b]['stem'],items[a]['stem']])
    f=dest/'数学关系表.csv'
    csvout(f,['当前题','历史题','本次关系','可以借用的推理','哪些条件或所求有变化','当前题结构','历史题结构','原表判定','有该历史的样本行','可用作成功类比的行','选作首选的行','图形提示','当前题原文','历史题原文'],out)
    with f.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    idx=[int(i) for z in rows for i in z['选作首选的行'].split()]
    assert len(rows)==len(set((v[0],v[1]) for v in out))==209
    assert len(idx)==len(set(idx))==162
    result=dict(build=d.name,records=len(rows),summary=Counter(z['本次关系'] for z in rows),selected=len(idx),
                image_selected=sum(len(z['选作首选的行'].split()) for z in rows if z['图形提示']),
                text_selected=sum(len(z['选作首选的行'].split()) for z in rows if not z['图形提示']),
                input=sha(d/'status.json'),sha=sha(f),api=0,updates=0)
    save(dest/'status.json',result);print(result)
if __name__=='__main__':
    d=OUT/sys.argv[1];dest=OUT/sys.argv[2];dest.mkdir();shutil.copy2(__file__,dest/'export.py')
    try:export(d,dest)
    except Exception as e:save(dest/'failed.json',dict(error=repr(e)));raise
