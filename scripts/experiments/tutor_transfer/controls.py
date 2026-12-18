"""Equal batch count and item count, plus replay of the exact collected experience."""
from pathlib import Path
import random,sys,shutil
from .lessons import choose,check,PRE,write,rows,read,digest
def run(dest,stages):
    dest.mkdir()
    root=dest.parent
    base=read(root/'pool01/pool.json')
    original=read(root/(stages[0]+'_in/manifest.json'))
    live=[];frozen=[]
    for k,s in enumerate(stages):
        folder=check(root/s)
        inputs=root/(s+'_in')
        assert read(folder/'config.json')['input']==digest(inputs/'manifest.json')
        groups=read(inputs/'live.json')
        fresh=choose(base,k,sum(map(len,groups)))
        assert len(fresh)==sum(map(len,groups))
        live.extend(groups)
        pos=0
        for g in groups:
            frozen.append(fresh[pos:pos+len(g)])
            pos+=len(g)
    def pooled(groups):
        items=sum(groups,[])
        random.Random(1216).shuffle(items)
        pos=0;result=[]
        for group in groups:
            result.append(items[pos:pos+len(group)])
            pos+=len(group)
        return result
    controls={'frozen':frozen,'once':pooled(frozen),'replay':pooled(live)}
    for name,groups in controls.items():
        write(dest/(name+'.json'),groups)
        print(name,[len(x) for x in groups],sum(len(x['step']) for x in sum(groups,[])))
    for f in ['train.jsonl','dev.jsonl']:shutil.copyfile(root/'panel01'/f,dest/f)
    cfg={k:original[k] for k in ('parent','lr','initial','learners')}
    cfg.update(stage=dest.name.removesuffix('_in'),kind='end',stages=stages,arms=list(controls),
               entry=digest(__file__),files={f.name:digest(f) for f in dest.iterdir()})
    write(dest/'manifest.json',cfg)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
