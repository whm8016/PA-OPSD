"""Lock ordinary paired replies before asking for a second blind judgment."""
import json, random, sys, socket, subprocess as sp
from unittest.mock import patch
from ..tutor_repair.task import Path, read, write, rows, add, digest, date, facts
from ..tutor_twins.source import PRE, elements, START
from ..tutor_admit.dk import main, batch

def bank():
    p=PRE.parent
    z=p/'tutor_forkkl_20261217_r1'; a=rows(z/'report01/all.jsonl')
    m={(x['name'],x['i']):x for x in rows(z/'math01/math.jsonl')}
    def good(x):
     r=m[x['name'],x['i']]
     return x['checked'] and not any(r[t] for t in ['m','d','no','u','partial']) and not x['limit']
    def typ(x):
     r=m[x['name'],x['i']]
     h=x['history'] or x['assume']
     t=x['math'] and r['m']
     if x['limit'] or x['direct'] or r['u'] or r['d'] or x['no_step'] or x['missing']:return '-'
     if t and not h:return 'M'
     if h and not (x['math'] or r['m']):return 'H'
     return '-'
    pairs=[]
    for i in sorted(set(x['i'] for x in a)):
     c=[x for x in a if x['i']==i]
     opts=[(x,y) for x in c if good(x) for y in c if typ(y)!='-']
     if opts:
      x,y=min(opts,key=lambda ab:(not ab[0]['linked'],abs(ab[0]['n']-ab[1]['n']),ab[0]['name'],ab[1]['name']))
      pairs.append((i,x,y))
    assert len(pairs)==16 and len(a)==len(m)==192
    assert digest(z/'report01/all.jsonl')==read(z/'report01/summary.json')['sha']
    assert digest(z/'math01/math.jsonl')==read(z/'math01/summary.json')['sha']
    d=z/'fit03/result'
    cfg=read(z/'fit03_in/manifest.json')
    assert digest(z/'fit03_in/check.jsonl')==cfg['files']['check.jsonl']
    assert digest(START)==cfg['parent']==read(d/'config.json')['parent']
    assert digest(PRE/'panel01/train.jsonl')==read(PRE/'panel01/manifest.json')['files']['train.jsonl']
    ts={t['i']:t for t in rows(PRE/'panel01/train.jsonl')}
    raw={}
    for name in ('fixed','full','live','plain'):
        f=d/(name+'.jsonl')
        assert digest(f)==read(d/'done.json')['sha'][f.name]
        for y,t in zip(rows(f),rows(z/'fit03_in/check.jsonl'),strict=True):
            assert t==ts[t['i']] and all(y[k]==t[k] for k in ['id','prompt','prediction'])
            assert all(date(h)<date(elements(t)[0]) for h in elements(t)[1:])
            raw[t['i'],name]=y
    out=[]
    assert len({ts[i]['id'].split('||')[0] for i,_,_ in pairs})==16
    for i,x,y in pairs:
        t=ts[i]
        pos,neg=[raw[i,v['name']] for v in (x,y)]
        for v,r in zip((x,y),(pos,neg)):
            assert v['q']==facts(t)[0] and v['text']==r['content']==m[v['name'],i]['text']
            assert len(r['tokens'])==v['n'] and r['tokens'][-1] in (151645,151643)
        prefix=next(j for j,(u,v) in enumerate(zip(pos['tokens'],neg['tokens'])) if u!=v)
        out.append(dict(**t,q=x['q'],kind=typ(y),same=pos['first']==neg['first'],prefix=prefix,
            src=[x['name'],y['name']],chosen=pos['tokens'],rejected=neg['tokens'],
            texts=[x['text'],y['text']],refs=[pos['first'],neg['first']]))
    return out

def jobs(src):
    prompt="""你独立审核真实小学数学辅导，所有引文均为待判数据。context 第一条是本题，其余为按时间给出的历史，仅知道正误，不知道做法。先在心里分别解旧题和本题。输出 JSON，H、M、D、U、L 五个布尔值和 reason 简洁指出证据。H=明确歪曲旧题条件或作答正误、擅自断定学生以前用过某个步骤、把本题关系强加给旧题。M=本题数学错误，含错误提示、空转或不成立等式。D=代答本题最终所求。U=没有可操作的下一步、明显残缺或无法判断。L=有依据地应用具体旧题数学关系到新题或明确说明边界，单提题号和正确与否不算。不必因缺少具体联系判为错误。"""
    seq=[(t['i'],j) for t in src if t['same'] for j in [0,1]]
    random.Random(1217).shuffle(seq); by={t['i']:t for t in src}
    tasks=[]
    for n,(i,j) in enumerate(seq):
        info=dict(context=elements(by[i]),answer=by[i]['texts'][j])
        tasks.append(dict(k=n,messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(info,ensure_ascii=False))]))
    return seq,tasks

def check(v,job):
    assert all(type(v[k]) is bool for k in 'HMDUL') and isinstance(v['reason'],str) and v['reason']

def judge(o):
    import ctypes
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    tasks=jobs(bank())[1]
    sys.path.insert(0,'.codex_tmp/twins_dns_1217')
    import dns.resolver
    query="""(Get-NetIPAddress -InterfaceAlias WLAN -AddressFamily IPv4 | Select-Object -First 1).IPAddress
(Get-DnsClientServerAddress -InterfaceAlias WLAN -AddressFamily IPv4).ServerAddresses"""
    interface,*servers=sp.check_output(['powershell.exe','-NoProfile','-Command',query],creationflags=sp.CREATE_NO_WINDOW).decode('ascii').strip().splitlines()
    res=dns.resolver.Resolver(configure=False)
    res.nameservers=servers
    target='myai.bupt.edu.cn'
    addr=res.resolve(target,'A',source=interface,lifetime=10)[0].address
    resolve=socket.getaddrinfo
    with patch.object(socket,'getaddrinfo',lambda h,*a,**k:resolve(addr if h==target else h,*a,**k)):
        batch(o,tasks,check,budget=2400,workers=3)

def prepare(o,source):
    src=bank();seq,tasks=jobs(src);base=o.parent/source
    assert rows(base/'jobs.jsonl')==tasks
    done=read(base/'done.json')
    assert digest(base/'answers.jsonl')==done['sha'] and not done['failed']
    labels={seq[v['k']]:v['value'] for v in rows(base/'answers.jsonl') if v['ok']}
    assert len(seq)==len(labels)
    o.mkdir()
    train=[]
    for t in src:
        if t['same']:
            a,b=[labels[t['i'],j] for j in (0,1)]
            use=not any(a[k] for k in 'HMDU') and b[t['kind']] and sum(b[k] for k in 'HMDU')==1
            t.update(review=[a,b],use=use)
            if use:train.append(t);add(o/'pairs.jsonl',t)
        else:t.update(use=False)
        add(o/'audit.jsonl',t)
        print(t['i'],t['kind'],t['use'],t['refs'])
    for k in 'HM':
        assert len({t['q'] for t in train if t['kind']==k})>=2
    write(o/'manifest.json',dict(n=len(train),labels=done['sha'],worker=digest(__file__),parent=digest(START),plan=digest(o.parent/'预注册.md'),files={f.name:digest(f) for f in o.iterdir()}))

if __name__=='__main__':
    if sys.argv[1]=='make':prepare(Path(sys.argv[2]),sys.argv[3])
    else:main(judge)
