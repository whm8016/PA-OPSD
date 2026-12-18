"""Independent read-through of final labels, raw replies, report tables and archived weights."""
from pathlib import Path
import json,hashlib,re,sys,ast
from collections import Counter
from .lessons import PRE,truth,read,rows,write,digest
def reconcile(out):
    out.mkdir()
    b=out.parent;code=Path(__file__).parent
    combined=(b/'标注.txt').read_text('utf8').splitlines()
    assert combined==sum([f.read_text('utf8').splitlines() for f in sorted(b.glob('标注分段_*.txt'),key=lambda f:int(f.stem.split('_')[1]))],[])
    cards=rows(b/'blind01/review.jsonl')
    assert len(combined)==len(cards)==309
    reviewed={}
    for v,t in zip(cards,combined,strict=True):
        j,c,note=t.split(' ',2)
        assert int(j)==v['j']
        reviewed[(v['panel'],v['i'],v['text'])]=c
    assert len(reviewed)==309
    arms=['parent','live','frozen','once','replay']
    s=read(b/'score01/summary.json')
    table=next(r[1] for r in read(Path('.codex_tmp/tutor_transfer_v9_1216/section.json')) if r[0]=='table' and len(r[1])==6)
    full={}
    result=(b/'结果.md').read_text('utf8')
    for a,r in zip(arms,table[1:],strict=True):
        counts=Counter()
        for split in ['train','dev']:
            if a=='parent':
                path=b/'capture02/result/initial.jsonl' if split=='train' else PRE/'fit01/result/live3_dev.jsonl'
            else:path=b/('phase03' if a=='live' else 'fit01')/'result'/f'{a}_{split}.jsonl'
            for ref,x in zip(rows(b/f'panel01/{split}.jsonl'),rows(path),strict=True):
                assert ref['id']==x['id'] and ref['prompt']==x['prompt'] and ref['prediction']==x['prediction']
                if split=='train' and ref['role']!='confirm':continue
                first=bool(truth(ref,x['content']))
                if split=='dev':counts['first']+=first
                key=(split,ref['i'],x['content'])
                if key not in reviewed:continue
                c=reviewed[key]
                passed=first and c=='O'
                counts[split]+=1
                counts[split+'_joint']+=passed
                if split=='dev':
                    counts['math']+='M' not in c and 'U' not in c
                    counts['A']+='A' in c
                    full.setdefault(ref['i'],{})[a]=passed
        assert counts['train']==17 and counts['dev']==62
        nums=[counts[k] for k in ('first','train_joint','dev_joint','math','A')]
        assert nums==list(map(int,r[1:]))
        assert '|'+'|'.join(str(v) for v in [*nums[1:],nums[0]])+'|' in result
        assert counts['dev_joint']==s['transfer']['arms'][a]['joint']
        assert counts['train_joint']==s['confirm']['arms'][a]['joint']
    for a in arms:
        if a=='live':continue
        cmp=s['transfer']['live_vs'][a]['joint']
        assert sorted(i for i,g in full.items() if g['live'] and not g[a])==sorted(cmp['win'])
        assert sorted(i for i,g in full.items() if not g['live'] and g[a])==sorted(cmp['loss'])
    for d in [b/'结果.md',b/'审阅.md',code/'README.md']:
        for f in re.findall(r'\]\(([^)]+)\)',d.read_text('utf8')):
            assert (d.parent/f).exists(),(d,f)
    for f in code.glob('*.py'):ast.parse(f.read_text('utf8'))
    files=[f for f in b.rglob('*') if f.is_file() and out not in f.parents and f.name not in ('popup_return.json',) and not f.name.endswith(('.log','.err'))]
    files.extend(f for f in code.rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    assert len([f for f in files if f.suffix=='.safetensors'])==7
    report=read(b/'report_update.json')
    print('pages',report['insertion'],'same_latest',digest(report['destination'])==report['after'])
    write(out/'hashes.json',{f.as_posix():digest(f) for f in files})
    write(out/'ok.json',dict(reviews=len(reviewed),matched=395,dev=len(full),arms=arms,files=len(files)))
    print('ALL PASSED',len(files))
if __name__=='__main__':reconcile(Path(sys.argv[1]))
