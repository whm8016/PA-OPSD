"""Equal-budget feedback readout. Only live consumes the most recent judgments."""
from .fit import *
import torch
def launch(o,key,python):
    stage=o.name+'_grade_'+key
    dest=o.parent/stage
    assert not dest.exists()
    cmd=[python,'-B','-X','utf8','-u','-m',__package__+'.review',str(dest),o.name,'fit',key]
    with open(str(dest)+'.worker.log','x',encoding='utf8') as h:
        p=sp.Popen(cmd,stdout=h,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
    add(o/'children.jsonl',dict(key=key,pid=p.pid,time=time.time()))
    return p
def train(o,python):
    assert o.name.startswith('train')
    b=o.parent
    sm=b/'smoke02'
    assert read(sm/'done.json')['reset'] and all(digest(sm/k)==v for k,v in read(sm/'done.json')['sha'].items())
    ts,first,net=setup(o)
    assert read(o/'bound.json')==read(sm/'bound.json')
    hold=rows(b/'panel01/reserve.jsonl')
    assert digest(b/'panel01/reserve.jsonl')==read(b/'binding.json')['files']['reserve.jsonl']
    write(o/'entry.json',dict(script=digest(__file__),smoke=digest(sm/'done.json'),order=['common1','plain1','live2','fixed2','plain2','live','fixed','plain']))
    processes={};meta={};codes={'parent':first}
    def wait_for(name):
        p=processes.pop(name)
        assert p.wait()==0,name
        add(o/'reviewed.jsonl',dict(stage=name,pid=p.pid,time=time.time()))
    for key,previous,stage,roundno in [
        ('common1',None,'parent',1),('plain1',None,None,1),
        ('live2','common1','common1',2),('fixed2','common1','parent',2),('plain2','plain1',None,2),
        ('live','live2','live2',3),('fixed','fixed2','parent',3),('plain','plain2',None,3)]:
        if stage in ('common1','live2'):
            wait_for(stage)
            codes[stage]=feedback(b,stage,o.name+'_grade_'+stage,codes['parent' if stage=='common1' else 'common1'],o.name)
        weights=codes[stage] if stage else {t['i']:'O+' for t in ts}
        source=stage or 'uniform'
        net.put(net.start)
        opt=optimizer(net)
        if previous:
            restore=o/(previous+'.pt')
            assert digest(restore)==meta[previous]['file']
            cp=torch.load(restore,map_location='cpu',weights_only=True)
            net.put(cp['weights']);opt.load_state_dict(cp['optimizer'])
            assert snapshot(net.flat())==meta[previous]['end']
            del cp
        before=net.flat()
        add(o/'schedule.jsonl',dict(key=key,round=roundno,previous=previous,role_source=source,codes=weights,start=snapshot(before)))
        for j in range(0,len(ts),4):
            rec=step(net,opt,ts[j:j+4],weights,key)
            assert rec['step']==(roundno-1)*3+j//4+1
            if key=='common1' and j==0:
                short=read(sm/'done.json')['step']
                add(o/'replay.jsonl',dict(same=short['post']==rec['post'],loss_error=abs(rec['loss']-short['loss']),norm_error=abs(rec['grad']-short['grad'])))
                assert rec['loss']==short['loss'] and rec['post']==short['post'] and rec['grad']==short['grad']
        current=net.flat()
        outfile=o/(key+'.pt')
        torch.save(dict(weights=current,optimizer=opt.state_dict()),outfile)
        del opt
        model=save(net,o/(key+'_adapter'),current)
        meta[key]=dict(key=key,file=digest(outfile),model=model,end=snapshot(current),step=rec['step'],
                       delta=float((current-before).double().norm()),from_parent=float((current-net.start).double().norm()))
        add(o/'updates.jsonl',meta[key])
        torch.cuda.empty_cache()
        generate(net,ts if roundno!=3 else hold,key)
        if roundno!=3:processes[key]=launch(o,key,python)
        write(o/(key+'_done.json'),dict(update=meta[key],sha=digest(o/(key+'.jsonl'))))
    for k in list(processes):wait_for(k)
    net.put(net.start)
    assert net.frozen() and torch.equal(net.start,net.flat())
    generate(net,hold,'parent_replay')
    old=rows(b/'start01/reserve.jsonl')
    new=rows(o/'parent_replay.jsonl')
    write(o/'parent_compare.json',dict(match=[a['tokens']==z['tokens'] for a,z in zip(old,new,strict=True)]))
    write(o/'done.json',dict(reset=True,sha={f.name:digest(f) for f in o.glob('*.jsonl')},meta=meta))
if __name__=='__main__':train(Path(sys.argv[1]),sys.argv[2])
