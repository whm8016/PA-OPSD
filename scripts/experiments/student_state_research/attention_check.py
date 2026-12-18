"""Use a single frozen model to isolate order errors and future effects."""
from common import *
from sequence_data import prepare,Panel,th
from deepfit import train,verify
import types
def run(out):
    old=RUN/'seq_42_01'/'code'/'net.py'
    checkfile(old,read(old.parent.parent/'config.json')['code']['net.py'])
    sign(out,[old,HERE/'net.py',source('semantic01')/'status.json'])
    before=old.read_text(encoding='utf8')
    after=(HERE/'net.py').read_text(encoding='utf8')
    alt=before[:before.index('class Recall')]+after[after.index('class Recall'):]
    flags=[before,alt,after]
    p=Panel()
    sets,b,assets,sizes,num,donor,scaler=prepare(p,source('features01'),source('swap01'),source('semantic01'),0,MONTHS[0])
    np.savez_compressed(out/'samples.npz',**sets)
    cur,log=train('akt',42,sizes,num,assets,b['tr'],8,False)
    cases={}
    for label,code in zip(['old','double_pool','double_and_suffix'],flags):
        space=types.ModuleType(label)
        exec(compile(code,str(old),'exec'),space.__dict__)
        model=space.Recall('akt',sizes,num)
        model.load_state_dict(cur.state_dict());model.eval()
        cases[label]=[]
        for z in b['te']:
            try:check=verify(model,z,assets)
            except AssertionError as exc:
                if label=='double_and_suffix' or type(exc.args[0])!=float:raise
                check={'reversed_error':exc.args[0],'failed':True}
            cases[label].append(check)
        print(label,'maximum',max(v['reversed_error'] for v in cases[label]),'batches',len(cases[label]))
    np.savez_compressed(out/'params.npz',**{k:v.detach().numpy() for k,v in cur.state_dict().items()})
    save(out/'verified.json',dict(conditions=cases,train=log))
