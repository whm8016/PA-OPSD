"""Keep the math role active until the actual corrected relation is exhibited."""
from .fit import *
import torch
def call(o,py,module,name,*args):
    path=o.parent/name
    cmd=[py,'-B','-X','utf8','-u','-m',__package__+'.'+module,str(path),*args]
    with open(str(path)+'.worker.log','x',encoding='utf8') as h:
        process=sp.run(cmd,stdout=h,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
    assert process.returncode==0
def state(o,key,previous):
    b=o.parent;z=read(b/key/'state.json')
    assert all(digest(b/(k+'_score')/'audit.jsonl')==v for k,v in z['hashes'].items())
    codes={int(i):c if c!='?' else previous[int(i)] for i,c in z['codes'].items()}
    return codes,z['active']
def run(o,py):
    b=o.parent;src=b/'train02'
    assert read(src/'done.json')['reset']
    ts,initial,net=setup(o)
    assert read(src/'bound.json')==read(o/'bound.json')==read(b/'smoke02/bound.json')
    assert read(b/'smoke02/done.json')['reset']
    write(o/'entry.json',dict(plan=digest(b/'再犯验证.md'),script=digest(__file__),proof=digest(Path(__file__).with_name('witness.py'))))
    root=read(src/'done.json')['meta']['common1']
    assert digest(src/'common1.pt')==root['file']
    cp=torch.load(src/'common1.pt',map_location='cpu',weights_only=True)
    net.put(cp['weights']);opt=optimizer(net);opt.load_state_dict(cp['optimizer']);del cp
    assert snapshot(net.flat())==root['end']
    assert all(int(st['step'])==3 for st in opt.state.values())
    codes=initial
    for name,source,n in [('retain2','proof04',2),('retain','proof_next',3)]:
        codes,active=state(o,source,codes)
        old=net.flat()
        add(o/'schedule.jsonl',dict(name=name,active=active,feedback=digest(b/source/'state.json'),codes=codes,pre=snapshot(old)))
        for j in range(0,12,4):
            result=step(net,opt,ts[j:j+4],codes,name)
            assert result['step']==(n-1)*3+j//4+1
        now=net.flat()
        path=o/(name+'.pt')
        torch.save(dict(weights=now,optimizer=opt.state_dict()),path)
        adapter=save(net,o/(name+'_adapter'),now)
        add(o/'updates.jsonl',dict(key=name,end=snapshot(now),model=adapter,state=digest(path),
            delta=float((now-old).double().norm()),from_parent=float((now-net.start).double().norm())))
        if n==2:
            generate(net,ts,name)
            call(o,py,'review','grade_retain2',o.name,'fit',name)
            call(o,py,'witness','proof_next','init01','train02_grade_common1','grade_retain2')
        else:
            hold=rows(b/'panel01/reserve.jsonl')
            assert digest(b/'panel01/reserve.jsonl')==read(b/'binding.json')['files']['reserve.jsonl']
            generate(net,hold,name)
    net.put(net.start)
    assert net.frozen() and torch.equal(net.flat(),net.start)
    write(o/'done.json',dict(reset=True,sha={x.name:digest(x) for x in o.glob('*.jsonl')}))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
