"""Cross-check both machines' artifact receipts and create a local experiment index."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import argparse,re
from . import R,O,read,rows,sha,dump,lines,hidden
from .batch import LANES

def kind(name,v):
    n=v['steps']
    assert n in (0,1,32) and v['api']==0
    smoke='smoke' in name
    if 'smoke' in v:
        assert v['smoke']==smoke
    if n==0:return '前向短批' if smoke else '零更新前向'
    assert (n==1)==smoke
    return '训练短批' if n==1 else '128 人续训'

def audit(stage,port):
    assert re.fullmatch('idle'+str(port)+'_[0-9]+',stage)
    p=R/stage
    s=read(p/'verified.json')
    data=read(p/'artifacts.json')
    assert s['port']==data['port']==port and s['uuid']==data['uuid']
    assert s['idle'] and not s['released'] and s['jobs']==len(data['files'])
    for t in ('first','second'):
        r=read(p/(t+'.json'))
        assert r['idle'] and not r['queue'] and s['uuid'] in r['gpu']
    assert read(p/'requested.json')['port']==port
    seen=(p/'visible.json').exists() and read(p/'visible.json')['visible']
    ok=(p/'ack.json').exists() and read(p/'ack.json')['code']>0
    assert seen or ok
    return data['files'],dict(folder=stage,checked=s['checked'],jobs=s['jobs'],idle=s['idle'],
       popup='visible' if seen else 'ack',released=False,proof=sha(p/'verified.json'),data=sha(p/'artifacts.json'))

def group(p,ports,archive):
    meta=read(p/'launched.json')
    who=[port for port,k in ports.items() if k in meta['command']]
    assert len(who)==1
    port=who[0]
    v=read(p/'verified.json')
    r=read(p/'returned.json')
    assert r['exit']==0 and v.get('passed',True) and v.get('ok',True)
    assert meta['remote']==r['source']=='opsd-bupt/runs/'+p.parent.name+'/'+p.name
    if archive:
        m=archive[port][meta['remote']]
        assert m['exit']==r['exit'] and m['evidence']==sha(p/'verified.json') and m['returned']==sha(p/'returned.json')
    states=rows(p/'polls.jsonl')
    t0=states[0]['time']
    t1=states[-1]['time']
    assert datetime.fromisoformat(t0)<=datetime.fromisoformat(t1)
    return dict(port=port,branch=p.parent.name.split('20_')[0].removeprefix('tutor_'),tag=p.name,
                kind=kind(p.name,v),first=t0,last=t1,steps=v['steps'],remote=meta['remote'],files=len(r['files']),
                evidence=sha(p/'verified.json'),log=sha(p/'polls.jsonl'),archive=r['archive'],path=p.as_posix())

def build(opts):
    assert re.fullmatch('[a-z0-9_]+',opts.tag)
    ports={n:read(R/f'access0{i}/access.json')['uuid'] for i,n in enumerate((21647,21592),1)}
    confirmed={}
    devices={}
    if opts.confirmed:
        for port,stage in zip(ports,opts.confirmed,strict=True):
            confirmed[port],devices[port]=audit(stage,port)
    records=[]
    waiting=[]
    for root in [R]+[O/('tutor_'+s+'20_20261220_r1') for s in LANES.values()]:
        for f in sorted(root.glob('*/launched.json')):
            if not (f.parent/'verified.json').is_file():
                waiting.append(str(f.parent))
                continue
            records.append(group(f.parent,ports,confirmed))
    assert len(records)==len({x['remote'] for x in records})
    full=[r for r in records if r['steps']==32]
    if confirmed:
        assert not waiting and len(full)==17
        assert all(set(s)=={r['remote'] for r in records if r['port']==n} for n,s in confirmed.items())
        from .placement import ARM
        assert {ARM[k].as_posix() for k in ARM}=={q['path'] for q in full}
    records.sort(key=lambda x:(x['port'],x['first']))
    stat={n:dict(Counter(q['kind'] for q in records if q['port']==n)) for n in ports}
    out=R/opts.tag
    out.mkdir()
    dump(out/'input.json',dict(code=sha(Path(__file__)),devices=devices,waiting=waiting,confirmed=bool(confirmed)))
    lines(out/'jobs.jsonl',records)
    doc=['# 两台北邮实例的作业记录','',
         ('交接以后的本会话任务全部已回传。两台均做了两次空闲检查并发出桌面提醒。平台释放尚须由用户确认。' if confirmed else '本页仅列出生成清单时已有回执的作业，正在运行的任务另见 input.json。'),
         '另一会话执行的原稿和强模型示范组不计入本表。每张卡一次只运行一项。时间使用本机记录的第一次和最后一次轮询，不能用作平台账单。技术短批只用于验证，完整续训从初始权重重新出发。','',
         '|实例端口|完整续训|训练短批|零更新前向|前向短批|',
         '|---|---:|---:|---:|---:|']
    for n,d in stat.items():
        doc.append('|'+str(n)+'|'+'|'.join(str(d.get(k,0)) for k in ['128 人续训','训练短批','零更新前向','前向短批'])+'|')
    doc.extend(['','初次非确定性技术批保留记录，不作正式对照。步骤为该运行真实优化步数。零步包含对已保存权重的测试、首次生成和辅助读数。每项可点开查看本地回执。','',
             '|端口|首次轮询|末次轮询|分支|作业与回执|类型|步数|','|---|---|---|---|---|---|---:|'])
    for r in records:
        path=Path(r['path'])
        url='../../'+path.parent.name+'/'+path.name+'/verified.json'
        doc.append('|'+ '|'.join(map(str,[r['port'],r['first'][11:19],r['last'][11:19],r['branch'],
              '['+r['tag']+']('+url+')',r['kind'],r['steps']]))+'|')
    (out/'逐项回执.md').write_text('\n'.join(doc)+'\n','utf8')
    dump(out/'summary.json',dict(n=len(records),complete=len(full),totals=stat,devices=devices,api=0,gpu=0))
    dump(out/'verified.json',dict(n=len(records),complete=bool(confirmed),api=0,gpu=0,files={d.name:sha(d) for d in out.iterdir()}))
    print(opts.tag,len(records),stat)

if __name__=='__main__':
    hidden()
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--confirmed',nargs=2)
    build(parser.parse_args())
