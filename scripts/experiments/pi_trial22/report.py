"""Local only, no requests. Keep overall separate from the four dimensions."""
import csv,io,os,time,datetime,statistics,ctypes
from .run import *
S=O/'score02'
KEYS=['history_score','strategy_score','coherence_score','comprehension_score']
def put(p,s):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(s,encoding='utf8',newline='')
    os.replace(tmp,p)
def snapshot(root,queue):
    d=read(S/'diagnosis.json')
    jobs=rows(S/'jobs.jsonl')
    raw=rows(D/'train02_retain_formal/result/generate/responses.jsonl')
    assert sha(D/'train02_retain_formal/result/generate/responses.jsonl')==read(S/'source.json')['responses']
    now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    s=['# SFT420 与特权信息试验',now,'','## retain 基线','',
       'Qwen2.5-7B-Instruct，retain 学情卡，420 人，105 步，监督含 EOS 共 69,574 token。开发 140 人。新 gate02 检索器未参与本轮。','',
       '外置诊断单项离线复核，正确 %d/140，Macro-F1 %.2f%%。四类召回依次为 %s。'%(d['correct'],d['report']['macro avg']['f1-score']*100,'、'.join('%s %d/%d'%(k,d['matrix'][i][i],sum(d['matrix'][i])) for i,k in enumerate(d['names']))),'',
       '140 份首答均以“小同学”起头，125 份以“小同学，之前”起头。训练示范分别为 397/420 和 90/420。首答中未见“刚才”。上述仅为字面统计。9 份达到 192 词元。','']
    vals=[];result=[];calls=S/'calls'
    for j,y in zip(jobs,raw,strict=True):
        assert j['id']==y['id']
        files=sorted(calls.glob(j['slot']+'.*.score'))
        v=read(files[-1]) if files else {}
        assert not v or v['key']==j['key']
        a=v.get('scores') or {}
        rr=[a[k] for k in KEYS] if a else []
        if rr: vals.append(rr)
        result.append([j['id'],y['prediction'],len(y['tokens']),y['content'],j['gold'],*(rr or ['']*4),statistics.mean(rr) if rr else '',a.get('overall_score','')])
    n=len(vals);nc=len(list(calls.glob('*.claim')))
    s+=['北邮 deepseek-v4-flash，LongTutor 原版 Content 函数单项，已评分 %d/140，实际请求 %d 次（含重试），上限 150 次。四维均分单独计算，overall 单列。'%(n,nc),'']
    if n==140 or (S/'status.json').exists():
        total=sum(map(sum,vals))/4
        score=dict(graded=n,n=140,calls=nc,bounds=[(total+(140-n)*m)/140 for m in (1,5)],four_mean=total/n if n else None,
                   dimensions=[statistics.mean(col) for col in zip(*vals)],overall=statistics.mean(v[-1] for v in result if v[-1]!='') if n else None)
        put(root/'content.json',json.dumps(score,ensure_ascii=False,indent=2))
        if n:s+=['|有效样本|历史|策略|连贯|易懂|四维均分|overall|','|---|---|---|---|---|---|---|',
            '|%d/140|'%n+'|'.join('%.3f'%x for x in score['dimensions']+[score['four_mean'],score['overall']])+'|','']
        if n<140:s+=['保留失败，全组均分范围 %.3f–%.3f。'%tuple(score['bounds']),'']
        if (S/'summary.json').exists():s+=['用量见 [请求汇总](../score02/summary.json)。该文件中的 bounds 字段为含 overall 的五项口径，主结果以本页及 content.json 的四维为准。','']
    out=io.StringIO();w=csv.writer(out)
    w.writerow('样本 预测诊断 词元 首答 专家原文 历史 策略 连贯 易懂 四维均分 综合'.split());w.writerows(result)
    if not (root/'首答140.csv').exists() or not (S/'status.json').exists():
        put(root/'首答140.csv','\ufeff'+out.getvalue())
    s+=['[首答、金标与分项](首答140.csv)','']
    p=O/'probe02_p128/verified.json'
    if p.exists():
        m=read(p)
        s+=['## 同一示范下教师的下一词预测','','训练池固定 128 人，对已复核示范按每人每词平均负对数概率，低表示更偏好这份示范。此处用示范前缀，无法推断学生独立作答表现。','',
        '|教师条件|损失|较公开降低人数|','|---|---|---|']
        for k,l in zip(('public','evidence','math','combined'),('公开输入','补充历史依据','补充数学提示','依据、联系与数学提示')):
            s+=['|%s|%.5f|%s|'%(l,m['nll'][k],str(m['wins'][k])+'/128' if k!='public' else '—')]
        s+=['','10 人无已核验相关题，历史组等同公开组，组合组仅加数学提示。辅助 A/B 草稿测试仅作格式诊断，详见原始 verified.json。','']
    rev=O/(queue+'_rev128')/'verified.json'
    if rev.exists():
        rr=read(rev)
        s+=['## 同一历史题的正误核对','','固定 128 人中 118 人有明确历史依据，97 次原作答正确，21 次错误。10 人不出此题。用内部题号固定一句话的前缀，比较“对”和“错”的 logits。第二次读取第一次实际选择。仅测指定记录，无法推断自然首答选题或教学质量。','',
        '|条件|命中 /118|原作答正确 /97|原作答错误 /21|纠正|改坏|平票按错|','|---|---|---|---|---|---|---|']
        for k,l in zip(('public','evidence','math','combined','self','locate','evidence_retry'),('首次','给历史依据','给数学提示','给组合备课','复核自己的草稿','复核并给时间位置','复核并重放原记录')):
            v=rr['by_mode'][k]
            s+=['|%s|%d|%d|%d|%d|%d|%d|'%(l,v['correct'],v['对'],v['错'],v['fix'],v['break'],v['tie'])]
        s+=['','重放原记录直接带有正确结果，只是信息上限对照。SCoRe 的多轮强化学习和 CriticOPD 的批评后后缀蒸馏均未在此步骤训练。','']
    s+=['## 独立续训进度','','共同起点 4744f362，固定训练 128 人、开发 140 人，短批各 4 人，仅检查梯度与读出。每次重新加载，短批权重不沿用。','',
        '|组别|短批|训练与回传|开发生成|','|---|---|---|---|']
    for arm,l in [('C','组合备课教师 + 示范'),('B','公开教师 + 示范'),('A','纯示范')]:
        v=O/(queue+'_'+arm+'_short');t=O/(queue+'_'+arm+'_fit')
        state='已核验' if (v/'verified.json').exists() else '处理中' if v.exists() else '等待'
        if (t/'verified.json').exists():
            proof=read(t/'verified.json');phase=f"{proof['steps']} 步已核验";count=proof['dev']
        else:
            phase='等待';count='—'
            if t.exists():phase='运行或回传中'
            if (t/'progress.log').exists():
                msg=(t/'progress.log').read_text('utf8')
                prog=re.findall('^'+arm+r' (\d+) (\d+)',msg,re.M)
                if prog:phase=prog[-1][1]+'/32 步'
                done=re.findall(r'^dev (\d+) ',msg,re.M)
                if done:count=done[-1]
        s+=['|%s|%s|%s|%s|'%(l,state,phase,count)]
    if (O/queue/'status.json').exists() and not read(O/queue/'status.json')['ok']: s+=['','**队列中断，见队列日志。**']
    s+=['','[试验说明和限制](../README.md) · [训练日志](../'+queue+'/run.log) · [评分日志](../score02/run.log) · [开场与长度](../readout01/开场与长度.md)']
    put(root/'进度与结果.md','\n'.join(s)+'\n')
if __name__=='__main__':
    root=O/sys.argv[1];queue=sys.argv[2]
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    dump(root/'config.json',dict(queue=queue,score=S.name,source=sha(Path(__file__)),console=False))
    for i in range(1200):
        try:snapshot(root,queue)
        except (PermissionError,json.JSONDecodeError):traceback.print_exc()
        if (S/'status.json').exists() and (O/queue/'status.json').exists():
            snapshot(root,queue);dump(root/'status.json',dict(ok=True));break
        time.sleep(15)
