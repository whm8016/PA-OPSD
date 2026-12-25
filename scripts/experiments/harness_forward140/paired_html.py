"""Produce an offline, no-network per-student evidence browser. No user key in the HTML."""
from .common import *
from .checks import LEGEND
from .paired_metrics import DIMS
import html,sys
CATEGORIES={'identical':'题与顺序均不变','changed':'可见题有变化','reordered':'只重排旧题'}
NAMES={'old':'旧卡 · 35 维兼容卡','new':'新卡 · teaching-v4','retain':'原训练输入 · retain','retrained':'另组重训 · teaching-v4'}
DNAME=dict(history='历史利用',strategy='策略',coherence='连贯',comprehension='理解')
def esc(x):
    return html.escape(str(x))
def info(doc):
    m=doc['mark'];v=doc['metrics']
    if m['risk']:return ('bad','无依据')
    if 'U' in m['flags']:return ('unsure','待核')
    if not m['history']:return ('none','未引用')
    return ('ok','有据')
def card(k,doc,named):
    m=doc['mark'];met=doc['metrics']
    status,label=info(doc)
    flags=' · '.join(LEGEND.get(c,'') if c!='D' else '给出答案或完整算式风险' for c in m['flags'])
    badges=''.join(f'<span>{DNAME[c]} <b>{int(met[c])}</b></span>' for c in DIMS)
    hist=[]
    for idx,(pos,ev) in enumerate(zip(doc['positions'],doc['card'],strict=True),1):
        matches=pos in m['official_positions']
        state='正确' if ev.endswith('正确') else '错误'
        code=ev.splitlines()[0];time=ev.split('时间: ')[-1].splitlines()[0]
        body=ev.split('知识点:')[0].strip().split('\n',1)[-1]
        summary=f'卡 {idx} · 历史 {pos} · {esc(code)}　<span class="{"hit" if state=="正确" else "miss"}">{state}</span>'
        gold='　• 专家明示' if code[1:-1] in named else ''
        hist.append(f'<details class="event {"linked" if matches else ""}" {"open" if matches else ""}><summary>{summary}{"　• 核对依据" if matches else ""}{gold}</summary><small>{esc(time)}</small><pre>{esc(body)}</pre></details>')
    context='\n\n'.join(p['role']+'\n'+p['content'] for p in doc['public'])
    return f"""<div class="side {status}" data-arm="{k}">
    <div class="head"><strong>{NAMES[k]}</strong><em>{label}</em></div>
    <div class="scores"><span>四维均分 <b>{met['content']:.2f}</b></span><span>overall <b>{int(met['overall'])}</b></span>{badges}</div>
    <small>预测 {esc(doc['prediction'])}　输入 {met['prompt_tokens']} · 生成 {met['tokens']} 词元　{'自然结束' if doc['stopped'] else '到上限未结束'}</small>
    <pre class="reply">{esc(doc['content'])}</pre>
    {f'<div class="flags">{esc(flags)}</div>' if flags else ''}
    {f'<p class="why">{esc(m["note"])}</p>' if m['note'] else ''}
    <div class="aside">可见历史　{len(hist)} 条</div>
    {''.join(hist) or '<div class="why">没有可引用的旧题</div>'}
    <details><summary>评分原文</summary><pre>{esc(doc['reason'])}</pre></details>
    <details><summary>实际 system 与 user 输入</summary><pre>{esc(context)}</pre></details>
    </div>"""

def student(x):
    a=x['arms']['old'];b=x['arms']['new']
    ao=a['metrics'];bo=b['metrics']
    delta=bo['content']-ao['content']
    risk='both' if ao['risk'] and bo['risk'] else 'gone' if ao['risk'] else 'added' if bo['risk'] else 'neither'
    codes=list({c for d in (a,b) for c in d['mark']['flags']})
    tags=' '.join(sorted(codes)+([risk,'risk'] if risk!='neither' else [risk])+(['cut'] if not (a['stopped'] and b['stopped']) else [])+
                  (['nohist'] if not ao['history_used'] or not bo['history_used'] else [])+
                  ['up' if delta>0 else 'down' if delta<0 else 'flat'])
    i=x['i'];qid=esc(x['qid'])
    named=x['expert_numbers']
    comp=''.join(card(k,x['arms'][k],named) for k in ['old','new'])
    more=card('retain',x['arms']['retain'],named)
    if 'retrained' in x['arms']:more+=card('retrained',x['arms']['retrained'],named)
    return f"""<article id="s{i}" data-num="{i}" data-qid="{qid}" data-group="{x['group']}" data-tags="{tags}">
    <div class="rowhead"><a href="#s{i}">第 {i} 人</a><span>题 {qid}</span><span>{CATEGORIES[x['group']]}</span><span>专家旧题号　{esc('、'.join(named) or '未明示')}</span><strong class="{'hit' if delta>0 else 'miss' if delta<0 else ''}">四维差 {delta:+.2f}</strong></div>
    <details class="current" open><summary>当前题与记录</summary><pre>{esc(x['current'])}</pre></details>
    <div class="compare">{comp}</div>
    <details class="extra"><summary>参考组首答与依据</summary><div class="compare">{more}</div></details>
    <details class="extra"><summary>官方参考回复（仅评分使用）</summary><pre>{esc(x['gold'])}</pre></details>
    </article>"""
def render(out,folder):
    source=folder/'students.jsonl'
    status=read(folder/'status.json')
    assert sha(source)==status['students'] and sha(folder/'report.json')==status['report']
    data=rows(source);assert len(data)==140
    rep=read(folder/'report.json')
    refs=NEW.parent/'final_audit01/dev.jsonl'
    assert sha(refs)==read(ROOT/'cite01/config.json')['ref']
    for x,y in zip(data,rows(refs),strict=True):
        assert x['id']==y['id'] and x['i']==y['i']
        x['expert_numbers']=y['ref']
    dump(out/'config.json',dict(data=sha(source),stats=sha(folder/'report.json'),entry=sha(Path(__file__)),template=sha(HERE/'paired_template.html'),refs=sha(refs),api=0))
    results=[]
    for k in ['old','new','retain','retrained']:
        if k not in rep['arms']:continue
        z=rep['arms'][k];v=z['mean'];c=z['count']
        results.append(f"""<tr><th>{NAMES[k]}</th><td>{v['content']:.4f}</td><td>{v['overall']:.4f}</td><td>{c['history_used']}</td><td>{c['certain']}</td><td>{c['risk']}</td><td>{c['R']}</td><td>{c['Q']}</td><td>{c['broad']-c['risk']}</td><td>{c['not_stopped']}</td></tr>""")
    change=rep['paired']['metrics'];dc=change['content'];dr=change['risk']
    note=(f"新减旧的四维均分变化为 {dc['delta']:+.3f}，按当前题聚类的 95% 区间为 [{dc['ci'][0]:+.3f}, {dc['ci'][1]:+.3f}]。"
          f"无依据首答变化为 {dr['delta']*100:+.2f} 个百分点，区间为 [{dr['ci'][0]*100:+.2f}, {dr['ci'][1]*100:+.2f}]。"
          f"仅旧卡出现 {dr['down']} 人，仅新卡出现 {dr['up']} 人，两版都出现 {dr['both']} 人。")
    htmlout=(HERE/'paired_template.html').read_text(encoding='utf8').replace('@@RESULTS@@',''.join(results)).replace('@@NOTE@@',note).replace(
           '@@EXTRA@@','另组重训使用同一新卡，历史标记来自独立任务的知组复核，不能与遮组复核混同。' if 'retrained' in rep['arms'] else '').replace(
           '@@ROWS@@','\n'.join(student(x) for x in data))
    page=out/'index.html'
    with page.open('x',encoding='utf8') as f:f.write(htmlout)
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(page.read_text(encoding='utf8'),'html.parser')
    articles=soup.select('article')
    assert len(articles)==140 and not soup.select('[src]') and not soup.select('link')
    for x,art in zip(data,articles,strict=True):
        assert art.get('id')==f"s{x['i']}" and x['id'] not in htmlout
        for k,d in x['arms'].items():
            side=art.select_one(f'[data-arm="{k}"]')
            assert side.select_one('.reply').get_text()==d['content']
            assert len(side.select('.event'))==len(d['card'])
            assert len(side.select('.linked'))==len(d['mark']['official_positions'])
    dump(out/'status.json',dict(n=140,path=str(page),sha=sha(page),responses=len(articles)*len(data[0]['arms'])))
    print('verified',page,sha(page))
if __name__=='__main__':render(Path(sys.argv[1]),ROOT/sys.argv[2])
