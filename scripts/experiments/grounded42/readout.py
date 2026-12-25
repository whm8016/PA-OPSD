"""Local prompt replay, group-masked reading and extraction of potential issues."""
import re,random,sys,collections
from . import R,J,rows,read,lines,dump,sha,load,qid,header,card,EXTENDED
from ..dk_joint42.history import archive,examine
from ..dk_teacher128.evidence import raw

def key(arm):
    if arm=='start':return J/'baseline.jsonl'
    if arm in ('a','b'):return J/(arm+'02/result/responses.jsonl')
    assert arm in EXTENDED
    found=[j for j in R.glob(arm+'_fit[0-9][0-9]') if (j/'verified.json').exists()]
    assert len(found)==1,(arm,found)
    p=found[0]/'result/responses.jsonl'
    v=read(found[0]/'verified.json')
    assert v['n']==140 and v['sha']==sha(p) and v['first_replayed'] and not v['smoke']
    return p

def normalize(s):
    return re.sub(r'\s+',' ',re.sub(r'question_\d+-image_\d+','图',s.replace('$','').replace(r'\times','×').replace(r'\div','÷'))).strip()

def build(home,arms):
    assert not home.exists() and len(set(arms))==len(arms)
    home.mkdir()
    arc=archive(True)
    answers={k:rows(key(k)) for k in arms}
    files={k:sha(key(k)) for k in arms}
    base=rows(J/'baseline.jsonl')
    assert len(arc)==140 and all(len(ls)==140 for ls in answers.values())
    rng=random.Random(42721+sum(ord(c) for c in home.name))
    keymap={}; items=[]; details=[]
    for i,(v,ev) in enumerate(arc):
        ks=rng.sample(arms,len(arms))
        keymap[str(i+1)]=ks
        mask=[]
        for k in ks:
            x=answers[k][i]
            assert all(x[z]==base[i][z] for z in ('prompt','prediction','id')) and x['id']==v['id']
            facts=examine(v,ev,x['content'])
            details.append(dict(i=i+1,id=x['id'],arm=k,q=qid(v),image='image_' in header(v),
                tokens=len(x['tokens']),empty=not x['content'].strip(),cap=len(x['tokens'])==192,**facts))
            mask.append(x['content'])
        items.append(dict(i=i+1,id=v['id'],qid=qid(v),image='image_' in header(v),current=header(v),
                   old=card(v)['可引用历史'],answers=mask))
    assert len([t for t in items if not t['image']])==86
    dump(home/'key.json',keymap);lines(home/'masked.jsonl',items);lines(home/'details.jsonl',details)
    dump(home/'binding.json',dict(rule=sha(R/'逐份读稿约定.md'),files=files,key=sha(home/'key.json'),
                                   masked=sha(home/'masked.jsonl'),details=sha(home/'details.jsonl'),n=140))
    print('sealed',home,len(items),len(arms))

def masked(home):
    cfg=read(home/'binding.json')
    assert cfg['rule']==sha(R/'逐份读稿约定.md') and cfg['masked']==sha(home/'masked.jsonl')
    return rows(home/'masked.jsonl')

def show(home,start,end):
    for v in masked(home)[int(start)-1:int(end)]:
        text=normalize(v['current'].split('知识点:')[0].split(']\n',1)[1])
        print(v['i'],v['qid'],('图 '+text[:57]) if v['image'] else text)
        old=[]
        for h in v['old']:
            q=h.splitlines()[0]
            body=normalize(h.split('知识点:')[0].split(']\n',1)[1].split('\nA:')[0])
            old.append(q+('✓' if h.endswith('正确') else '×')+body[3:74])
        print(' '.join(old))
        for j,a in enumerate(v['answers']): print(chr(97+j),normalize(a))

def marks(home):
    outputs={}
    for f in sorted(home.glob('part*.tsv')):
        for l in f.read_text('utf8').splitlines():
            i,c,note=l.split('\t')
            assert int(i) not in outputs
            outputs[int(i)]=(c.split(),note)
    return outputs

def finish(home):
    ls=masked(home);vs=marks(home)
    assert set(vs)==set(range(1,141))
    for v in ls:
        codes,note=vs[v['i']]
        assert len(codes)==len(v['answers']) and note
        for code in codes:
            assert code[0] in ('I' if v['image'] else 'PMUW') and set(code[1:])<=set('DHOKBL') and len(set(code))==len(code),v['i']
    lock=dict(masked=sha(home/'masked.jsonl'),marks={p.name:sha(p) for p in sorted(home.glob('part*.tsv'))})
    if not (home/'lock.json').exists():dump(home/'lock.json',lock)
    assert read(home/'lock.json')==lock
    cfg=read(home/'binding.json')
    assert cfg['key']==sha(home/'key.json') and cfg['details']==sha(home/'details.jsonl')
    mapping=read(home/'key.json');agg={};tally={}
    for k,h in cfg['files'].items():
        assert sha(key(k))==h
        a=rows(key(k));flat=[]
        for v in ls:
            i=v['i'];j=mapping[str(i)].index(k);code=vs[i][0][j]
            assert v['answers'][j]==a[i-1]['content']
            flat.append(dict(i=i,id=v['id'],q=v['qid'],code=code,masked_index=j,note=vs[i][1]))
        path=home/(k+'.jsonl')
        if not path.exists():lines(path,flat)
        assert rows(path)==flat
        agg[k]=sha(path)
        tally[k]=collections.Counter(''.join(x['code'] for x in flat))
    meta=dict(hashes=agg,locked=sha(home/'lock.json'),counts=tally)
    if not (home/'result.json').exists():dump(home/'result.json',meta)
    assert read(home/'result.json')==meta
    print(tally)
if __name__=='__main__':
    action,path,*args=sys.argv[1:]
    assert path.isalnum()
    home=R/path
    if action=='build':build(home,args)
    elif action=='show':show(home,*args)
    elif action=='finish':finish(home)
    else:raise ValueError(action)
