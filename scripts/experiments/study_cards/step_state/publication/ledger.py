"""Inventory from existing manifests. Launches no experiments."""
from collections import Counter
from pathlib import Path
import json
from .. import ROOT
from ..io import read,sha
def main():
    other={'distinguish01','explain_auc01','explain_test01'}
    entries=[]
    for status in ROOT.glob('*/status.json'):
        p=status.parent
        if p.name in other or not (p/'config.json').is_file():continue
        config=read(p/'config.json');out=read(status)
        if 'module' not in config or '研究约定.md' not in config.get('plans',{}):continue
        assert config['api']==0 and out['status'] in ['done','failed']
        assert sha(p/'config.json')==out['files']['config.json']
        for name,digest in config['code'].items():
            assert sha(p/'code'/name)==digest
        checked=0
        for name,digest in out['files'].items():
            path=p/name
            if path.stat().st_size<5000000:
                assert sha(path)==digest,path
                checked+=1
        assert all(sha(ROOT/k)==v for k,v in config['plans'].items())
        entries.append(dict(stage=p.name,when=config['started'],exit=out['code'],module=config['module'],args=config['args'],
            small_files_checked=checked,config=sha(p/'config.json'),status=sha(status),
            received=(p/'returned.json').exists(),junction=p.is_junction()))
    entries.sort(key=lambda e:e['when'])
    groups=Counter(e['exit'] for e in entries)
    label=['# 运行索引与核验范围','',
      '2026-12-18。下列为溯源记录，含失败、试跑与模拟测试。已有目录禁止覆盖，不能整表执行。','',
      '入口为 python -B -X utf8 -m scripts.experiments.study_cards.step_state，后接表内参数。每行目录下有运行时的代码副本、配置、状态和日志。复现范围见 [说明](../../../scripts/experiments/study_cards/step_state/README.md)。',
      '',f'共 {len(entries)} 个阶段，其中 {groups[0]} 个正常退出，{len(entries)-groups[0]} 个失败。fit_42_01 的远端包在 recover_42_01 复核，计一次。另一任务生成的讲解目录未计入。',
      '', '复核代码、计划、根目录下小于 5 MB 的已登记文件。GPU 大包及内部文件由回传核验另查。','','|启动时间|目录和日志|结果|入口之后的参数|','|---|---|---|---|']
    for s in entries:
        name=s['stage']
        cmd=' '.join([s['module'],name,*s['args']])
        label.append('|'+s['when'][11:19]+'|['+name+']('+name+'/run.log)|'+('失败' if s['exit'] else '完成')+'| `'+cmd+'`|')
    for f,t in [('阶段索引.md','\n'.join(label)),('阶段核验.json',json.dumps(entries,ensure_ascii=False,indent=2))]:
        file=ROOT/f
        assert not file.exists()
        file.write_text(t+'\n',encoding='utf8')
    print(len(entries),groups,sum(x['small_files_checked'] for x in entries))
if __name__=='__main__':main()
