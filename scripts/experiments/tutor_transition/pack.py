from .index import *
from ..tutor_admit.assess import blind
ARMS=['plain','generic','first','unordered','ordered','plan','cold','hot']
BASE_ARMS=ARMS.copy()
ARMS+=['plan_id','cold_id','hot_id']
def one(b,stage,ids):
    d=b/stage;answers=rows(d/'answers.jsonl')
    assert digest(d/'answers.jsonl')==read(d/'done.json')['sha']
    assert digest(d/'jobs.jsonl')==read(d/'config.json')['inputs']
    cards=skills(b)
    prefix='\n'+RULE
    shared={'plain':'','generic':prefix}
    for j,k in enumerate(ARMS[2:5],1):
        shared[k]=prefix+'\n备课经验（仅供参考，不转述范例）\n'+'\n'.join(label+'　'+cards[j][f] for label,f in zip(['适用','动作','禁用','可学','避免'],FIELDS))
    ts={t['i']:t for t in panel()}
    out={i:shared.copy() for i in ts}
    failures=[]
    for j,u,z in zip(indexed(b) if ids else tasks(b),rows(d/'jobs.jsonl'),answers,strict=True):
        assert j==u and z['k']==j['k'];i=j['i'];arm=j['arm']
        assert arm not in out[i]
        if not z['ok']:
            failures.append([i,arm]);out[i][arm]=prefix;continue
        y=unpack(z['value'],j) if ids else z['value'];checkplan(y,j)
        oid=y['old'];_,good,bad=facts(ts[i]);assert (oid in good)!=(oid in bad)
        outcome='做对' if oid in good else '做错'
        out[i][arm]=prefix+f"\n仅供你核对，勿复述备课标签。\n旧题[{oid}]学生{outcome}，题中写着「{y['past']}」\n当前题写着「{y['now']}」\n联系　{y['bridge']}\n第一步　{y['next']}"
    assert all(set(v)==set(BASE_ARMS) for v in out.values())
    return out,failures
def tails(b,stage):
    a,x=one(b,stage,False);v,y=one(b,'index01',True)
    for i in a:
        for k in ['plan','cold','hot']:a[i][k+'_id']=v[i][k]
    return a,x+[[i,k+'_id'] for i,k in y]
def pack(o,stage):
    b=o.parent;o.mkdir();tok=Tokenizer.from_file(str(TOK))
    out,failed=tails(b,stage)
    binding=read(b/'binding.json')
    assert binding['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    replay=A/'fit02_in/replay.jsonl'
    assert digest(replay)==read(A/'fit02_in/manifest.json')['files'][replay.name]
    shutil.copyfile(replay,o/replay.name)
    lens={k:[] for k in ARMS}
    for t in panel():
        for k in ARMS:
            v=encode(t,out[t['i']][k],tok)
            assert v['public'][1:]==t['public'][1:] and len(v['prompt'])+192<=4096
            lens[k].append(len(v['prompt'])-len(t['prompt']))
            add(o/(k+'.jsonl'),v)
    write(o/'manifest.json',dict(stage=o.name.removesuffix('_in'),seed=1216,parent=binding['parent'],plan=digest(b/'预注册.md'),
        files={f.name:digest(f) for f in o.glob('*.jsonl')},code={'worker.py':digest(HERE/'worker.py')},arms=ARMS,
        n=24,steps=0,api=0,limit=192,batch=12,add_tokens=lens,fallback=failed,plans=stage,supplement=digest(b/"片段编号.md")))
    print('fallback',failed,'avg additional tokens',{k:round(sum(v)/24,1) for k,v in lens.items()})
if __name__=='__main__':pack(Path(sys.argv[1]),sys.argv[2])
