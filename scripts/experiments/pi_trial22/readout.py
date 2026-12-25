"""Post-transfer, offline only. No API. Do not label this as official grading."""
from .run import *
import time,datetime,csv
from collections import Counter
def go(root,queue):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    config=read(O/'probe02/manifest.json')
    dev=rows(O/'probe02/dev.jsonl')
    flags=['小同学','小同学，之前','刚才','之前','做对','做错']
    results={}
    def check(arm,src,ad):
        rr=rows(src)
        assert len(rr)==140
        lines=[]
        for x,y in zip(dev,rr,strict=True):
            assert (x['id'],x['prediction'])==(y['id'],y['prediction'])
            a=y['content'];r=dict(id=x['id'],text=a,n=len(y['tokens']),empty=not a.strip(),
                limit=len(y['tokens'])==192,**{k:a.startswith(k) if k.startswith('小同学') else k in a for k in flags})
            lines.append(r)
        save(root/f'{arm}.jsonl',lines)
        z={k:sum(x[k] for x in lines) for k in ['empty','limit']+flags}
        z.update(people=len(rr),avg=statistics.mean(x['n'] for x in lines),source=sha(src),model=ad)
        results[arm]=z
        dump(root/f'{arm}.json',z)
        print(arm,z,flush=True)
        table=['# 开发 140 人无特权首答的措辞检查','','只计字面出现，不能判定历史事实、数学及教学是否正确。A 是纯示范，B 是公开教师，C 是组合备课教师。各组按回传核验时间更新。','',
               '|组别|小同学开头|小同学，之前开头|含刚才|含之前|含做对|含做错|平均词元|到上限|空白|','|---|---|---|---|---|---|---|---|---|---|']
        for a,r in results.items():
            table.append('|'+a+'|'+'|'.join(str(r[k]) for k in flags)+'|%.1f|%d|%d|'%(r['avg'],r['limit'],r['empty']))
        (root/'开场与长度.md').write_text('\n'.join(table)+'\n',encoding='utf8')
    dump(root/'config.json',dict(entry=sha(Path(__file__)),queue=queue,ids=config['dev'],api=0))
    check('retain',D/'train02_retain_formal/result/generate/responses.jsonl',PIN)
    for _ in range(1440):
        for arm in 'CBA':
            job=O/(queue+'_'+arm+'_fit')
            if arm not in results and (job/'verified.json').exists():
                proof=read(job/'verified.json')
                assert proof['steps']==32 and proof['dev']==140 and proof['parent']==PIN
                assert proof['sha']==sha(job/'result/responses.jsonl')
                check(arm,job/'result/responses.jsonl',proof['final'])
        if len(results)==4 or (O/queue/'status.json').exists():break
        time.sleep(15)
    dump(root/'status.json',dict(ok=len(results)==4,available=list(results)))
if __name__=='__main__':go(O/sys.argv[1],sys.argv[2])
