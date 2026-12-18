from .plan import *
from ..tutor_branch.source import TOK,Tokenizer
import random,hashlib
def run(o,stage):
    o.mkdir()
    b=o.parent;d=b/stage;src=b/(stage+'_in');f=d/'result'
    ret=read(d/'returned.json')
    assert ret['rc']=='0' and ret['sha']==digest(d/'return.tar')
    done=read(f/'done.json');cfg=read(f/'config.json');m=read(src/'manifest.json')
    assert cfg['input']==digest(src/'manifest.json') and stage==cfg['stage']==m['stage']
    assert m['parent']==cfg['parent']==read(OLD/'cycle03/result/live_receipt.json')['sha']
    assert cfg['lr']==0 and cfg['seed']==1216 and done['frozen']
    assert m['plan']==cfg['plan']==digest(b/'预注册.md')
    assert done['worker']==m['code']['worker.py']==digest(d/'worker.py')
    assert digest(d/'engine.py')==cfg['code'][0]==digest(OLD/'cycle03/engine.py')
    for folder,hs in [(f,done['hashes']),(src,m['files'])]:
        for name,h in hs.items():assert digest(folder/name)==h
    tok=Tokenizer.from_file(str(TOK))
    result=dict(api=0,passed=True,stage=stage,worker=done['worker'],checked=digest(__file__))
    if m['kind']=='probe':
        for r,x in zip(rows(f/'original.jsonl'),rows(OLD/'cycle03/result/live_train.jsonl')[:16],strict=True):
            assert all(r[k]==x[k] for k in ['id','prompt','prediction','tokens','content'])
        notes=rows(f/'skills.jsonl')
        assert len(notes)==15
        srcs={r['i']:r for r in rows(src/'source.jsonl')}
        for x in notes:
            ex=srcs[x['i']];text=x['public'][1]['content']
            assert ex['problem'] in text and ex['positive'] in text
            assert (ex['negative'] in text)==(x['mode']!='single')
            assert '有效片段：'+ex['negative' if x['mode']=='flip' else 'positive'] in text
            assert tok.decode(x['tokens'])==x['text'] and len(x['tokens'])<=144
            assert text in tok.decode(x['prompt'])
        assert len({(x['i'],x['mode']) for x in notes})==15
        result.update(restored=16,n=15,sha=digest(f/'skills.jsonl'),limit=sum(len(x['tokens'])==144 for x in notes))
    else:
        ts=rows(src/'targets.jsonl')
        teachers={(u['i'],u['arm']):u for u in rows(f/'teacher.jsonl')}
        assert len(ts)==12 and len(teachers)==72
        bank={(a['i'],a['mode']):a['text'] for a in rows(src/'skills.jsonl')}
        keys=list(ASSIGN)
        mapping=[];pool={};length={}
        for tag in ['plain','general','single','pair','flip','swap']:
            lens=[]
            for t,r in zip(ts,rows(f/(tag+'.jsonl')),strict=True):
                assert t['id']==r['id'] and t['prediction']==r['prediction']
                i=t['i'];u=teachers[i,tag];cue=u['cue'];a=t['source']
                assert t['public'][1:]==u['public'][1:]
                assert u['public'][0]['content'].startswith(t['public'][0]['content'])
                if tag=='plain':assert cue=='' and t['prompt']==r['prompt'] and t['public']==u['public']
                if tag in ('pair','single','flip'):assert cue==bank[a,tag]
                if tag=='swap':assert cue==bank[keys[(keys.index(a)+1)%len(keys)],'pair']
                if tag=='general':assert cue.startswith('先核实题目条件')
                assert all(v['content'] in tok.decode(r['prompt']) for v in u['public'])
                assert len(r['tokens'])<=192 and tok.decode(r['tokens'])==r['content']
                lens.append(len(r['prompt'])-len(t['prompt']))
                h=hashlib.sha256((r['id']+'\n'+r['content']).encode()).hexdigest()
                pool[h]=dict(key=h,i=i,text=r['content'])
                mapping.append(dict(i=i,source=a,arm=tag,key=h,boundary=t['boundary'],first=bool(truth(t,r['content'])),limit=len(r['tokens'])==192))
            length[tag]=lens
        uniq=list(pool.values());random.Random(1217).shuffle(uniq);uniq.sort(key=lambda x:x['i'])
        for j,x in enumerate(uniq,1):x['j']=j;add(o/'blind.jsonl',x)
        for row in mapping:add(o/'links.jsonl',dict(row,j=pool[row['key']]['j']))
        result.update(n=len(mapping),unique=len(uniq),extra=length,blind=digest(o/'blind.jsonl'),links=digest(o/'links.jsonl'))
    write(o/'passed.json',result)
    print(stage,result['n'],result.get('unique'),result.get('limit'))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
