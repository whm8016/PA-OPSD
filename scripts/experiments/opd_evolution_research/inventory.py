"""Audit every archived stage, including preserved failures, without updating any previous stage."""
from .common import *
from collections import Counter
def run(out,mode='interim'):
    assert mode in ('interim','final')
    records=[];totals=Counter();programs=0;blobs=0;clocks=[]
    stable={'研究约定.md','二次核查约定.md','原稿错处核验约定.md','自由续写与隔离约定.md',
            '两代试训约定.md','部署读出约定.md','核查完整起草.md','数学核查手册.md'}
    versions={}
    for status in sorted(ROOT.glob('*/status.json')):
        root=status.parent
        if root==out:continue
        s=read(status);state=s['status']
        if state=='running':
            assert mode=='interim',root
            continue
        assert state in ('failed','done') and ((s['code']==0)==(state=='done'))
        for k,h in s['files'].items():
            assert sha(root/k)==h,(root,k)
            blobs+=1
        f=read(root/'config.json')
        for name,h in f['code'].items():
            assert sha(root/'code'/name)==h,(root,name)
            programs+=1
        for name,h in f['plans'].items():
            if name in stable:assert sha(ROOT/name)==h,(root,name)
            versions.setdefault(name,[]).append((root.name,h))
        entry=f['module'];args=f['args'];time=f['started']
        if entry=='judge_live':
            assert f['api_limit']==168 and s['api']==f['api'] and not f['retries']
            attempts=rows(root/'attempts.jsonl') if (root/'attempts.jsonl').exists() else []
            assert len(attempts)==s['api']<=f['api_limit']
            for a in attempts:
                assert read(ROOT/'third_content_42_J'/(a['request']+'.claim'))==a
        else:assert f['api']==0
        spec=root/'payload/bind.json';slot=None;return_ok=None;acts=0;planned=0
        if spec.exists():
            pin=read(spec);slot=pin.get('scope','teacher_replay')
            planned=pin.get('planned_updates',0)
            assert pin['api']==0 and pin['spec']==sha(root/'config.json')
            for k,h in pin['files'].items():assert sha(spec.parent/k)==h
            if (root/'returned.json').exists():
                data=read(root/'returned.json')
                assert sha(root/'return.tar')==data['archive']
                for k,h in data['files'].items():
                    assert sha(root/k)==h,(root.name,k)
                    blobs+=1
                return_ok=data['exit']==0
                if state=='done':
                    assert return_ok
                    results=read(root/'result/done.json')
                    assert results['api']==0
                    acts=results['updates']
                    assert acts==planned
                    clocks.append(dict(stage=root.name,seconds=results.get('seconds',0),peak=results.get('peak')))
                elif (root/'result/steps.jsonl').exists():acts=len(rows(root/'result/steps.jsonl'))
            elif state=='done':raise AssertionError(root)
        totals[state]+=1
        records.append(dict(stage=root.name,module=entry,args=args,start=time,finish=s['finish'],status=state,
           exit=s['code'],manifest=sha(status),hardware=slot,planned=planned,updates=acts,ok=return_ok,api=f['api']))
    records.sort(key=lambda r:r['start'])
    lines(out/'samples.jsonl',records);lines(out/'compute.jsonl',clocks)
    write(out/'notes.json',versions)
    tab=['# 第三路按时间排列的运行清单','','每行链接对应的冻结参数与运行日志。文件校验见原目录的 status.json。每次复跑请使用新目录。未进入阶段启动器的手工阅读和文件排版不计。','',
        '|开始|阶段|模块和参数|状态|有效更新|日志|','|---|---|---|---|---:|---|']
    for z in records:
        t=z['stage'];cmd=' '.join([z['module'],*z['args']])
        tab.append('| '+z['start'][:19].replace('T',' ')+' | ['+t+'](../'+t+'/config.json) | '+cmd+' | '+z['status']+' | '+str(z['updates'])+' | [打开](../'+t+'/run.log) |')
    (out/'清单.md').write_text('\n'.join(tab)+'\n',encoding='utf8')
    spent=sum(z['api'] for z in records)
    if mode=='final':assert spent==len(list((ROOT/'third_content_42_J').glob('*.claim')))<=168
    summary=dict(counts=totals,mode=mode,outputs=blobs,snapshots=programs,completed_gpu=len(clocks),
             confirmed_seconds=sum(x['seconds'] for x in clocks),api=spent,steps=0,
             updates=sum(v['updates'] for v in records),failed=[z['stage'] for z in records if z['status']=='failed'])
    write(out/'info.json',summary);print(summary)
