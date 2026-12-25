"""Frozen model only. Whole-step preference and first divergent token are distinct."""
from boot import net,tok,cfg,tr,warm,read,out,parent,start,params
import torch,time,json
@torch.no_grad()
def run():
    net.eval()
    torch.use_deterministic_algorithms(True)
    for x in read('fit'):
        p=tr.op.ids(tok,x['public'])
        item=dict(id=x['id'],i=x['i'],active=x['active'],prompt=p)
        if x['active']:
            a=x['action']
            k=a['k']
            pre=x['old'][:k]
            t=tr.op.ids(tok,x['teacher'])
            item.update(t=t,k=k,pre=pre,kind=x['kind'])
            assert a['a'][0]!=a['b'][0] and len(t)+k+max(len(a['a']),len(a['b']))<32768
            for name,z in [('public',p),('hint',t)]:
                def scores(seq):
                    y=tr.frozen(net,z+pre,seq).float()
                    assert not y.requires_grad
                    return y.log_softmax(-1)[torch.arange(len(seq)),torch.tensor(seq,device=y.device)].tolist(),y[0]
                yes,y=scores(a['a'])
                no,w=scores(a['b'])
                item[name]=dict(new=yes,old=no,margin=float(y[a['a'][0]]-y[a['b'][0]]),gap=sum(yes)/len(yes)-sum(no)/len(no))
                if name=='public':
                    base=y.softmax(-1)
                else:
                    q=y.softmax(-1)
                    item['direction']=float((q-base)[a['a'][0]]-(q-base)[a['b'][0]])
        else:
            y=tr.frozen(net,p,x['demo'][:1])
            item['demo_first']=float(y[0].float().log_softmax(-1)[x['demo'][0]])
        tr.append(out/'probe.jsonl',item)
    warm.audit(net,parent,initial=True)
    assert all(v.grad is None for v in params)
    (out/'done.json').write_text(json.dumps(dict(steps=0,elapsed=time.time()-start,teacher=warm.validate(parent),count=len(read('fit')))))
run()
