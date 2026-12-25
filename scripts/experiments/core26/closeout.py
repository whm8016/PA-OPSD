"""Final read-only checks on both archives. Write only to a new receipt directory."""
from . import *
from .plan import verify
from .tables import save,tab,row
from urllib.parse import unquote
from datetime import datetime
from collections import Counter
import re,sys

def relative_links(path):
    found=[]
    for href in re.findall(r'\]\(([^)\n]+)\)',path.read_text('utf-8-sig')):
        raw=unquote(href.split('#')[0].split('?')[0])
        if raw.startswith(('http:','https:')) or not raw:continue
        file=raw.removeprefix('file:///')
        assert (path.parent/file).exists(),(path,href)
        found.append(href)
    return found
def census(folder,tag):
    records=[]
    for d in sorted(folder.iterdir()):
        if not d.is_dir() or d.name==tag:continue
        state=''
        for f in ('verified.json','interrupted.json','after.json','pause_after_completed_batch.json','binding.json','status.json','pytest.log'):
            if not (d/f).exists():continue
            state=f
            if f=='pytest.log':state=(d/f).read_text('utf8').strip().splitlines()[-1]
            break
        else:
            f=None
            state={'before01':'初版代码快照','content':'按请求记账','audit01':'初查中断','dry01':'匹配未完成',
                   'dry02':'匹配未完成','index01':'索引未完成','links01':'空目录，后用 links02',
                   'trace01':'含零步对照，检查中止','idle01':'空目录，后用 idle02',
                   'trace_qa01':'界面试验未通过','materials_qa01':'界面试验未通过'}.get(d.name,'中间材料，见日志')
        records.append(dict(root=folder.name,name=d.name,state=state,receipt=sha(d/f) if f else None))
    return records

def run(tag,doc,ppt):
    plan=verify();prior=R.with_name('core26_20261221_r1')
    assert len(plan['fit'])==128 and len(plan['dev'])==140
    for path,sub in [(prior,'idle02'),(R,'idle01')]:
        d=path/sub
        q=read(d/'artifacts.json')
        assert len(q['jobs'])==18 and all(sha(path/n/'verified.json')==w['verification'] for n,w in q['jobs'].items())
        assert read(d/'verified.json')['idle']
    sums=read(R/'summary01/verified.json')
    assert all(sha(R/k/'verified.json')==v for k,v in sums['inputs'].items())
    assert sums['report']==sha(R/'结果.md')
    a=read(R/'account01/verified.json')
    assert a['scheduled_complete'] and a['cumulative_calls']<=1000 and a['requests_outstanding']==0
    for k in ['account01','recap01','view01','tables01','plus01','accord01','changes01','score01']:
        assert (R/k/'verified.json').is_file()
    ms=read(R/doc/'verified.json');slides=read(R/ppt/'verified.json')
    assert sha(ms['destination'])==ms['updated'] and sha(slides['path'])==slides['published']
    assert not ms['changed'] and not slides['different_pages']
    files=[R/'审阅.md',R/'结果.md',R/'题号来源.md',R/'旧错怎样重现.md',R/'选项复核.md',R/'旧题监督.md',
          R/'教师看到了什么.md',R/'第72人怎样训练.md',R/'前向核查.md',R/'复测约定.md',R/'tables01/全部结果表.md',
          R/'training_table01/训练与诊断.md',R/'plus01/加入OPSD.md',R/'accord01/教学分与数学.md',
          R/'sequence01/第一步.md',R/'patterns01/长度与提及.md',R/'sensitivity01/宽松判读.md',S/'README.md']
    linked={rel(f):relative_links(f) for f in files}
    rec=[];logs=[]
    for f in (prior,R):
        rec+=census(f,tag)
        for q in sorted(f.glob('*.log')):
            start=q.with_suffix('.start.json')
            if tag in q.name:continue
            logs.append(dict(root=f.name,log=q.name,sha=sha(q),size=q.stat().st_size,launch=sha(start) if start.exists() else None))
    code={rel(f):sha(f) for f in [*S.glob('*.py'),*S.glob('*.js'),*S.glob('*.html'),*S.glob('*.tsv'),Path('tests/test_core26.py')]}
    d=R/tag;d.mkdir()
    lines(d/'directories.jsonl',rec);lines(d/'logs.jsonl',logs);dump(d/'links.json',linked);dump(d/'sources.json',code)
    t=['# 两轮核验记录索引','',
        '目录中的文件名表示可核对的记录类型。verified.json 是相应步骤自己的核对回执，binding.json 是已锁定的输入包，后者不代表已获评分。中断目录、暂停账本和未通过测试均保留。按归档阶段分组，目录名不代表时间先后。','',
        '[程序散列](sources.json) · [全部流程日志索引](logs.jsonl) · [目录与回执散列](directories.jsonl) · [本地引用核查](links.json)','',
        '首轮 18 份设备任务记录只用于回查。复测有 14 份在北邮执行，另 4 份按短批和全量分别复用原始模型及 SFT420。教学评分另算。数据、权重、证据和费用以各自回执为准。']
    for root in [prior,R]:
        t+=['','## '+root.name]
        tab(t,'目录 核对记录或状态')
        for u in rec:
            if u['root']==root.name:t.append(row('['+u['name']+'](../../'+root.name+'/'+u['name']+'/)',u['state']))
    save(d,'归档目录.md',t)
    dump(d/'verified.json',dict(report=sha(R/'结果.md'),at=datetime.now().astimezone().isoformat(),
        directory_count=len(rec),log_count=len(logs),code_count=len(code),checked_links=sum(len(v) for v in linked.values()),
        training=128,dev=140,word=sha(R/doc/'verified.json'),slides=sha(R/ppt/'verified.json'),
        files={f.name:sha(f) for f in d.iterdir()},api=0))
    print('archive checks',len(rec),len(logs),len(code),sum(len(v) for v in linked.values()))
if __name__=='__main__':run(*sys.argv[1:])
