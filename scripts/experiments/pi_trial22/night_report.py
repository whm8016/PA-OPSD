"""Local morning readout. Scores are accepted only for complete verified runs."""
import csv
import ctypes
import datetime
import io
import json
import re
import sys
import time
import traceback
from collections import Counter
import numpy as np
from .run import O, D, PIN, rows, read, sha, dump, SRC
from .report import put, KEYS
from .corrections import detect, history
from ..dk_teacher128.grade import budget

QUEUE=O/'night01'
GRADE=O/'nightGrade01'
NAMES={'S':'起点 SFT420','A':'纯示范续训','B':'公开教师','C':'完整备课','D':'历史证据',
       'E':'数学提示','F':'首错局部纠正','G':'具体批评重写','H':'通用提醒重写'}
DEV=rows(O/'probe02/dev.jsonl')
QIDS=[x['public'][1]['content'].splitlines()[1] for x in DEV]
assert len(DEV)==140 and len(set(QIDS))==92
GROUPS=np.unique(QIDS,return_inverse=True)[1]
WEIGHTS=np.random.default_rng(42).multinomial(92,[1/92]*92,size=20000)[:,GROUPS]
CACHE={}

def paired(a,b):
    diff=np.array(a)-np.array(b)
    vals=(WEIGHTS@diff)/WEIGHTS.sum(axis=1)
    lo,hi=np.quantile(vals,[.025,.975])
    return dict(mean=float(diff.mean()),lo=float(lo),hi=float(hi),wins=int(sum(diff>0)),
                ties=int(sum(diff==0)),losses=int(sum(diff<0)))

def job_for(arm):
    if arm=='S':
        return D/'train02_retain_formal','已核验'
    if arm in 'ABC':
        job=O/f'queue01_{arm}_fit'
    else:
        if (QUEUE/f'{arm}.failed.json').exists():
            return None,'核验失败，见回执'
        done=QUEUE/f'{arm}.done.json'
        if done.exists():
            job=O/read(done)['job']
        else:
            p=QUEUE/f'{arm}.progress.json'
            if not p.exists():
                return None,'等待空卡'
            job=O/read(p)['job']
            if '_short_' in job.name:
                return None,'真实短批'
    if (job/'verified.json').exists() and (arm in 'ABC' or (QUEUE/f'{arm}.done.json').exists()):
        return job,'已核验'
    p=job/'progress.log'
    if p.exists():
        text=p.read_text('utf8')
        if re.search(r'DONE [1-9]',text):
            return None,'异常，待重试'
        gen=re.findall(r'^dev (\d+)',text,re.M)
        steps=re.findall('^'+arm+r' \d+ (\d+)',text,re.M)
        if gen:
            return None,f'生成 {gen[-1]}/140'
        if steps:
            return None,f'{steps[-1]}/32 步'
    return None,'等待或载入'

def load_run(arm,job):
    if job.name in CACHE:
        return CACHE[job.name]
    verified=read(job/'verified.json')
    path=job/('result/generate/responses.jsonl' if arm=='S' else 'result/responses.jsonl')
    if arm=='S':
        assert sha(path)==read(O/'score02/source.json')['responses']
    else:
        assert verified['steps']==32 and verified['parent']==PIN and verified['fit']==128
        assert sha(path)==verified['sha'] and verified['dev']==140
    replies=rows(path)
    for x,y in zip(DEV,replies,strict=True):
        assert x['id']==y['id'] and x['prediction']==y['prediction']
        if arm!='S':
            assert y['prompt']==CACHE['train02_retain_formal'][0][x['id']]['prompt']
    info=[]
    if arm in 'FGH':
        for v in rows(job/'result/rollouts.jsonl'):
            change=v['intervention']
            if change['accepted']:
                info.append(dict(id=v['id'],kind=change['change']['kind'],cut=change['cut'],
                    original=change['original'],stop=change['draft_stop'],note=change['change']['note'],
                    corrected=change['change']['target'] if arm=='F' else v['response'],
                    direct=sum(v['keep']) if arm=='F' else len(v['tokens'])-change['cut']))
        assert len(info)==verified['interventions']
    CACHE[job.name]=({v['id']:v for v in replies},info)
    return CACHE[job.name]

def write_table(root,name,header,values):
    buf=io.StringIO()
    w=csv.writer(buf)
    w.writerow(header)
    w.writerows(values)
    put(root/name,'\ufeff'+buf.getvalue())

def report(root):
    now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    calls,extra=budget(GRADE/'calls')
    assert calls+140<=1000
    usage=Counter()
    for path in (GRADE/'calls').glob('*.json'):
        usage.update({k:v for k,v in (read(path).get('usage') or {}).items() if type(v)==int})
    stats={}; complete={};details=[];actions=[]; evidence=[]
    table=['# 北邮双卡夜间实验',now,'',
        '统一起点为 retain SFT420，权重 4744f362。A 至 H 各自从该权重续训固定 128 人、32 步。开发集 140 人、92 道当前题，无特权首答，贪心单条生成，上限 192 词元。','',
        '|组别|进度|触发 /128|评分 /140|历史|策略|连贯|易懂|四维均分|综合|',
        '|---|---|---|---|---|---|---|---|---|---|']
    for arm,title in NAMES.items():
        job,state=job_for(arm)
        entry=stats[arm]=dict(state=state)
        scorefile=O/'score02/results.jsonl' if arm=='S' else GRADE/(arm+'.results.jsonl')
        trigger='—';values=['—']*6
        count='本地核验' if arm in 'GH' else '等待'
        if job:
            responses,changes=load_run(arm,job)
            entry.update(job=job.name,n=len(responses),interventions=len(changes))
            if arm in 'FGH':
                trigger=str(len(changes))
                entry['by_kind']=dict(Counter(v['kind'] for v in changes))
                actions.extend([[arm,*r.values()] for r in changes])
            result=rows(scorefile) if scorefile.exists() else None
            if result is not None:
                assert [v['id'] for v in result]==list(responses)
                graded=[v['result'].get('scores') for v in result]
                count=str(sum(bool(v) for v in graded))
                entry['graded']=int(count)
                if all(graded):
                    dims=np.array([[v[k] for k in KEYS] for v in graded])
                    complete[arm]=dims.mean(axis=1)
                    numbers=[*dims.mean(axis=0),float(complete[arm].mean()),float(np.mean([v['overall_score'] for v in graded]))]
                    values=['%.3f'%n for n in numbers]
                    entry['values']=numbers
            elif arm in 'ABCDEF':
                count=str(sum(bool(read(p).get('scores')) for p in (GRADE/'calls').glob(arm+'_*.score')))+' 份回执'
            flags=Counter()
            for i,x in enumerate(DEV):
                y=responses[x['id']]
                text=y['content']
                issue=detect(text,history(x))
                flags.update(dict(template=int(text.startswith('小同学，之前')),time_word=int('刚才' in text),
                    cap=int(len(y['tokens'])==192),empty=int(not text.strip()),length=len(y['tokens']),
                    review=int(bool(issue)),past=int('之前' in text or '那道' in text or '当时' in text)))
                g=result[i]['result'].get('scores') if result else None
                details.append([arm,i+1,QIDS[i],x['id'],len(y['tokens']),text,issue[0] if issue else '',
                    *([g[k] for k in KEYS]+[np.mean([g[k] for k in KEYS]),g['overall_score']] if g else ['']*6)])
            entry['flags']=dict(flags)
            evidence.append(f"|{arm}|{flags['template']}|{flags['past']}|{flags['time_word']}|{flags['review']}|{flags['length']/140:.1f}|{flags['cap']}|{flags['empty']}|")
        table.append('|'+ '|'.join([arm+' '+title,state,trigger,count,*values])+'|')
    pairs={}
    table+=['','北邮 deepseek-v4-flash，经 LongTutor 原版 Content 函数逐题打分。四项平均，综合分单列。S 已用 140 次，新增 %d 次，含重试 %d 次。新增请求已返回 %d 词元。仅在 140 人全部有效时列均分。G/H 只做本地核验。'%(calls,extra,usage['total_tokens']),
        '','## 同题差值','', '|比较|四维差值|95% 区间|升 / 平 / 降|','|---|---|---|---|']
    for x,y in ('AS','BS','CS','CA','CB','DB','EB','CD','CE','FA','FS'):
        if x in complete and y in complete:
            p=pairs[x+y]=paired(complete[x],complete[y])
            table.append(f"|{x} − {y}|{p['mean']:+.3f}|[{p['lo']:+.3f}, {p['hi']:+.3f}]|{p['wins']} / {p['ties']} / {p['losses']}|")
    table+=['','以当前题为簇，种子 42，重抽 20,000 次。单种子、多次使用开发集。C 对 B 仅改变教师输入。C 同时含证据、两题联系及数学提示。','',
            '## 首答排查，每组 140 人','','|组别|小同学，之前开头|含回顾词|含刚才|首句待核|平均词元|到上限|空白|','|---|---|---|---|---|---|---|---|',*evidence,'',
            '首句待核只检查部分历史结果、数字和过程陈述，命中需读原文。回顾词统计“之前、那道、当时”。F 只更新纠正片段，G/H 对改写后缀计算 KL。未触发时 F 回到纯示范，G/H 回到完整备课。诊断来自共同外置分类器，离线复核 81/140，Macro-F1 52.48%。','',
            '[首答与评分](首答与评分.csv) · [逐次纠正](逐次纠正.csv) · [配置与局限](../README.md) · [核验明细](summary.json)']
    write_table(root,'首答与评分.csv','组别 序号 当前题 样本 词元 首答 待查 历史 策略 连贯 易懂 四维 综合'.split(),details)
    write_table(root,'逐次纠正.csv','组别 样本 原因 前缀词元 草稿 正常停止 反馈 纠正内容 监督词元'.split(),actions)
    put(root/'summary.json',json.dumps(dict(updated=now,runs=stats,paired=pairs,usage=usage,calls=calls,retries=extra),ensure_ascii=False,indent=2))
    put(root/'夜间结果.md','\n'.join(table)+'\n')
    return len(evidence)==9 and (GRADE/'status.json').exists()

if __name__=='__main__':
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    root=O/sys.argv[1]
    dump(root/'config.json',dict(entry=sha(SRC/'night_report.py'),ids=[x['id'] for x in DEV],api=0))
    for _ in range(1500):
        try:
            if report(root):
                dump(root/'status.json',dict(ok=True))
                break
        except Exception:
            traceback.print_exc()
        time.sleep(30)
