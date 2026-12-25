"""Blind single-answer review, split only for annotation, always report the full panel."""
import sys,os,random,secrets,hashlib,collections,re,csv
from .analyze import *
from .score import verify_source

def content(s):
    return s.split('知识点:')[0].strip()
def noimage(s):
    return re.sub(r'(question_\d+-image_\d+)(\.\w+)?',r'[图\1]',s)
def prepare(out,arm,job):
    root=out.parent
    path=get_paths('v4_public')[1] if arm=='S' else verify_source(root,arm,job)
    dev,g,qs,diag=inputs()
    replies=rows(path)
    assert len(replies)==140
    # Keep one stable assignment per person, but shuffle display within reviewers.
    order=list(range(140))
    random.Random(9341).shuffle(order)
    groups=[order[:70],order[70:]]
    m=[]; files={}
    for part,indices in enumerate(groups,1):
        secrets.SystemRandom().shuffle(indices)
        data=[];cards=[]
        for j,idx in enumerate(indices,1):
            x=dev[idx];ans=replies[idx]
            assert x['id']==ans['id'] and ans['prompt']==prompt(x['public'])
            cur,tail=x['public'][1]['content'].split("学情记录\n")
            hist=json.loads(tail.splitlines()[0])
            history=hist['可引用历史']
            label=f'{part}-{j:02}'
            rec=dict(label=label,public=x['public'],reply=ans['content'])
            data.append(rec)
            rendered=[label+' 本题 '+content(cur).replace('当前题\n','').replace('\n',' ')]
            for k,h in enumerate(history):
                stamp=h.split('时间: ')[-1].splitlines()[0]
                origin=hist['原始历史位置'][k]
                rendered.append("旧 "+h.split("结果: ")[-1]+' '+stamp+' '+content(h).replace('\n',' '))
            rendered.append('当前时间 '+cur.split('时间: ')[-1].splitlines()[0]+'\n回复 '+ans['content'].replace('\n',' / '))
            cards.append('\n'.join(rendered))
            m.append(dict(label=label,i=idx+1,id=x['id'],arm=arm,text=hashlib.sha256(ans['content'].encode()).hexdigest()))
        save(out/f'source{part}.jsonl',data)
        for k in range(0,70,7):
            name=f'view{part}_{k//7+1:02}.txt'
            (out/name).write_text('\n\n'.join(cards[k:k+7]),encoding='utf8')
            files[name]=sha(out/name)
    save(out/'mapping.jsonl',m)
    dump(out/'verified.json',dict(path=str(path),source=sha(path),map=sha(out/'mapping.jsonl'),n=140,dev=sha(V/'pack01/v4/dev.jsonl'),files=files,arm=arm,api=0,code=sha(Path(__file__))))
def collect(out,*names):
    root=out.parent
    results=[];stats={};blinds=[]
    for name in names:
        d=root/name
        conf=read(d/'verified.json')
        assert conf['source']==sha(Path(conf['path'])) and conf['map']==sha(d/'mapping.jsonl')
        assert all(sha(d/k)==h for k,h in conf['files'].items())
        r=rows(Path(conf['path']))
        m=rows(d/'mapping.jsonl')
        table={x['label']:x for x in m}
        assert len(m)==len(table)==140
        arm=conf['arm']
        assert arm not in stats
        entries=[]
        for part in (1,2):
            file=d/f'labels{part}.tsv'
            lines=file.read_text('utf-8-sig').splitlines()
            assert len(lines)==70,(file,len(lines))
            for line in lines:
                key,history,mathflag,direct,note=line.split('\t')
                assert key.startswith(str(part)+'-') and history in ['S','N','U','E'] and mathflag in ['K','E','U'] and direct in ['0','1'] and note.strip()
                x=table.pop(key)
                assert x['arm']==arm and x['text']==hashlib.sha256(r[x['i']-1]['content'].encode()).hexdigest()
                entries.append(dict(**x,history=history,math=mathflag,direct=int(direct),note=note))
            blinds.append(dict(path=str(file),sha=sha(file)))
        assert not table
        stats[arm]=dict(n=len(entries),history=Counter(x['history'] for x in entries),math=Counter(x['math'] for x in entries),
             direct=sum(x['direct'] for x in entries),any_error=sum(x['history']=='E' or x['math']=='E' for x in entries))
        results.extend(sorted(entries,key=lambda z:z['i']))
    save(out/'reviews.jsonl',results)
    print(stats)
    dump(out/'verified.json',dict(stats=stats,blinds=blinds,n=len(results),checks=sha(out/'reviews.jsonl'),api=0))
if __name__=='__main__':
    fn={'prepare':prepare,'collect':collect}[sys.argv[2]]
    fn(Path(sys.argv[1]),*sys.argv[3:])
