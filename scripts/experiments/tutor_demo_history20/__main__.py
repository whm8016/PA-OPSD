import sys
from . import *

def run():
    command,tag,*args=sys.argv[1:]
    assert command in ['prepare','verify'] and all(re.fullmatch(r'[a-z0-9_]+',k) for k in [tag,*args])
    dest=ROOT/tag
    dest.mkdir(parents=True)
    dump(dest/'start.json',dict(operation=command,tag=tag,inputs=args,status='running'))
    try:
        manifest,data,examples=prepare()
        dump(dest/'input.json',manifest)
        lines(dest/'manifest.jsonl',data)
        lines(dest/'same_pair.jsonl',examples)
        if command=='prepare':
            assert not args
            stats=dict(replaced=sum(x['replaced'] for x in data),unchanged=[x['i'] for x in data if not x['replaced']],
                       pairs=len(examples),students=len({p['i'] for y in examples for p in y['people']}))
        else:
            source,marks=args
            original=ROOT/source
            prepared=read(original/'verified.json')
            for f in ('input.json','manifest.jsonl','same_pair.jsonl'):
                assert prepared['files'][f]==sha(dest/f)==sha(original/f)
            labels=(ROOT/(marks+'.txt')).read_text('utf8').strip().splitlines()
            raw=score(data,labels)
            lines(dest/'checks.jsonl',raw)
            stats={k:summarize([r for r in raw if k=='all' or r['image']==(k=='image')]) for k in ('all','image','text')}
            stats['labels']=sha(ROOT/(marks+'.txt'))
            stats['source']=sha(original/'verified.json')
        dump(dest/'summary.json',stats)
        print(stats)
        (dest/'run.log').write_text('Payloads and 128 cards matched. '+command+' complete.\n','utf8')
        dump(dest/'state.json',dict(operation=command,inputs=args,status='finished'))
        dump(dest/'verified.json',dict(api=0,gpu=0,steps=0,code={p.name:sha(p) for p in CODE},
                                    files={p.name:sha(p) for p in dest.iterdir()}))
    except Exception as e:
        dump(dest/'failed.json',dict(operation=command,inputs=args,status='failed',reason=repr(e)))
        raise

if __name__=='__main__':run()
