"""Static, self-contained reply reader for paired comparisons."""
import sys,json
from pathlib import Path
from .analysis import names, cols, versus
from .panel import root,obj,read,sha,dump,prev,it
folder=Path(__file__).resolve().parent

def build(out):
    rows=read(out/'paired.jsonl')
    summary=obj(out/'summary.json')
    cases=read(root/'plan01/cases.jsonl')
    tasks={(t['i'],t['arm']):t['chat'][1]['content'] for t in read(root/'plan01/tasks.jsonl')}
    prior={r['row']:r for r in read(prev/'result01/paired.jsonl')}
    examples={z['i']:z['content'] for z in read(root/'gpu01/result/responses.jsonl')}
    t={x['i']:x['content'] for x in read(root/'gpuanchor01/result/responses.jsonl')}
    u={(x['i'],x['arm']):x['content'] for x in read(root/'gpuabstract01/result/responses.jsonl')}
    hint={x['row']:x['after'].strip() for x in read(root/'plananchor01/cases.jsonl')}
    title={x['row']:x['title'] for x in read(root/'planabstract01/cases.jsonl')}
    regression=[]
    for x in cases:
        i=x['row']
        extra=dict(T=t[i],S=u.get((i,'S')),U=u.get((i,'U')),hint=hint[i],title=title.get(i))
        if not x['stress']:
            next(r for r in rows if r['row']==i)['extra']=extra
        if x['stress']:
            r=prior[i]
            k='P' if i==50 else 'M'
            regression.append(dict(row=i,qid=x['qid'],stem=r['stem'],older=r['new_stem'],newer=it[x['new']]['stem'] if x['new'] else '',old=r['views'][k]['content'],new=examples[i],arm=k,extra=extra))
    notes=folder/'notes.psv'
    notes=dict((int(t.split('|')[0]),t.split('|')[1]) for t in notes.read_text('utf-8-sig').splitlines() if t) if notes.exists() else {}
    for x in rows:
        x['note']=notes.get(x['row'],'')
        x['inputs']={a:tasks[x['row'],v] for a,v in x['slots'].items()}
    data=dict(rows=rows,regression=regression,names=names,cols=cols,versus=versus,means={k:v['mean'] for k,v in summary['arm'].items()},g=summary['groups']['有匹配']['effects']['M-N'],e=summary['effects']['M-E'])
    text=(folder/'layout.html').read_text('utf-8-sig')
    f=out/'教师端五组对照.html'
    with f.open('x',encoding='utf8') as s:s.write(text.replace('@@DATA@@',json.dumps(data,ensure_ascii=False).replace('</','<\\/')))
    dump(out/'regression.json',regression)
    print(sha(f))
if __name__=='__main__':build(root/sys.argv[1])
