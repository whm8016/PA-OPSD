"""Lock history, select traceable failure spans, reconstruct matched offline baselines."""
from pathlib import Path
import shutil,sys,random
from ..tutor_repair.task import read,write,digest,rows,facts,add
from ..tutor_transfer.lessons import bounds
from ..tutor_branch.source import truth,Tokenizer,TOK
S=Path(__file__).parent
def setup(o,k):
    b=o.parent; a=b.parent/'tutor_inheritance_20261216_r1'
    cfg=read(a/'pairs01/config.json')
    gate=read(a/'audit_short02/passed.json')
    assert gate['passed'] and gate['parent']==cfg['start'] and gate['loss']==digest(S.parent/'tutor_inheritance/loss.py')
    sc=read(b/'screen01/config.json')
    assert sc['plan']==digest(b/'预注册.md') and sc['n']==18
    stage=o.name.removesuffix('_in')
    assert 1<=k<=4 and stage.startswith('cycle' if k<4 else 'static')
    o.mkdir()
    for src,name,h in [(a/'pairs01','train.jsonl',cfg),(b/'screen01','confirm.jsonl',sc)]:
        assert digest(src/name)==h['files'][name]
        shutil.copyfile(src/name,o/name)
    assert digest(a/'pairs01/pairs.jsonl')==cfg['files']['pairs.jsonl']
    seeds=[dict(x,origin='parent') for x in rows(a/'pairs01/pairs.jsonl')]
    orig={x['q'] for x in seeds}
    assert len(orig)==6
    train=rows(o/'train.jsonl')
    valid={t['i'] for t in train if t['role'] in ('studentA','studentB')}
    assert len(valid)==34 and valid=={t['i'] for t in rows(b/'screen01/feedback.jsonl')}
    m=dict(stage=stage,loaded=0,prior=None,lr=1e-5,seed=1216,api=0,parent=cfg['start'],config=cfg['config'],
           origins={'parent':cfg['previous']},plan=sc['plan'],code={'worker.py':digest(S/'worker.py'),'loss.py':gate['loss']},builder=digest(__file__))
    past=[]
    for j in range(1,k):
        prev='cycle0'+str(j)
        ok=read(b/('audit_'+prev)/'passed.json')
        f=b/prev/'result'
        assert ok['passed'] and ok['stage']==prev and ok['n']==3*j
        m['origins'][prev]=digest(f/'live_train.jsonl')
        past.extend(read(b/(prev+'_in')/'live.json'))
    if k==4:
        def shuffle(sequence):
            seq=sequence[:];random.Random(1216).shuffle(seq);return seq
        groups={'frozen':seeds*3,'once':shuffle(seeds*3),'shuffled':shuffle(past),'replay':past,
                'ce':past,'first':past,'shift':past}
    elif k==1:groups={'live':seeds}
    else:
        rec=read(f/'live_receipt.json')
        m.update(prior=prev,loaded=rec['count'],weight=rec['sha'],state=rec['state'])
        selection=b/(prev+'_review.json')
        review=read(selection);m.update(review=digest(selection))
        assert set(map(int,review))<=valid
        pool=[];tok=Tokenizer.from_file(str(TOK))
        for t,r in zip(train,rows(f/'live_train.jsonl'),strict=True):
            i=t['i']
            if str(i) not in review:continue
            err,reason=review[str(i)]
            assert reason and truth(t,r['content']) and t['id']==r['id']
            l,u,bad=bounds(tok,r,err)
            pre=r['tokens'][:l];tail=r['tokens'][u:]
            while tail and tail[-1] in [151645,151643]:tail=tail[:-1]
            x,y=tok.decode(pre),tok.decode(tail)
            assert x+err+y==r['content'] and y and truth(t,x) and bad[0]!=tail[0]
            assert tok.decode(pre+tail)==x+y and len(r['tokens'])<192
            pool.append(dict(i=i,id=r['id'],q=facts(t)[0],origin=prev,source=m['origins'][prev],
                            pre=pre,bad=bad,tail=tail,x=x,b=err,y=y,reason=reason))
        chosen={}
        for r in sorted(pool,key=lambda r:(r['q'] in orig,r['q'],r['i']))+seeds:
            chosen.setdefault(r['q'],r)
        groups={'live':list(chosen.values())[:6]}
    for key,v in groups.items():
        assert len(v)==(6 if k<4 else 18) and all(r['i'] in valid for r in v)
        write(o/(key+'.json'),v)
        print(key,sum(len(t['tail']) for t in v),[(r['i'],r['origin']) for r in v] if key=='live' else '')
    m['arms']={key:(key if key in ['ce','first','shift'] else 'delta') for key in groups}
    m['files']={f.name:digest(f) for f in o.iterdir()}
    write(o/'manifest.json',m)
if __name__=='__main__':setup(Path(sys.argv[1]),int(sys.argv[2]))
