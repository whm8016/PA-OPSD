"""Offline view of exact public evidence, original answers and review labels."""
from .v5_run import R,sha,rows,dump,read
from pathlib import Path
from html import escape as e
from html.parser import HTMLParser
import sys
out=Path(sys.argv[1]);src=R/sys.argv[2]
data=rows(src/'rows.jsonl')
assert len(data)==560
labels=dict(full='原完整卡',first='只留第一题',main='最多两道主选',candidate='保守修订卡')
t=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>140 人公开历史与首答对照</title>
<style>body{background:#f3f6fa;color:#162e44;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:1480px;margin:auto;padding:18px}h1{font-size:26px}h2{font-size:21px}h3{font-size:17px;margin:0}a{color:#005b78}summary,a,select{cursor:pointer}select,input{font:inherit;padding:4px;max-width:100%;margin:4px}article{scroll-margin-top:130px;padding-top:6px;margin-top:18px;border-top:2px solid #b9c9d4}nav{position:sticky;top:0;background:#e1edf5;padding:8px;border:1px solid #cedbe5;border-radius:8px}pre,.q{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}pre{font-size:15px}details{background:#edf3f7;padding:6px;margin:8px 0}section{background:white;padding:16px;border-radius:8px;border-top:4px solid #458596;min-width:0}section.bad{border-color:#b43d2c}section.unknown{border-color:#cb8a21}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}small{color:#45586c}aside{color:#924124}summary{color:#0a5267} @media(max-width:760px){.grid{grid-template-columns:1fr}body{padding:10px;font-size:15px}nav{position:static}}</style>
<h1>同一位学生，换学情卡后回答有什么变化？</h1>
<p>固定第一轮 SFT420，单人贪心生成，最多 192 词元。原始首答未经改写。Content 是官方四项平均，历史事实由 Codex 对照当次可见记录复核。待定与无依据分列。训练稿、教师信息和封存集均未参与推理。</p>
<p>保守修订卡在开发集只改变 <a href="#s53">第 53 人</a> 和 <a href="#s70">第 70 人</a>。其他例子有 <a href="#s21">空卡编造</a>、<a href="#s96">说反正误</a>、<a href="#s114">人物混淆</a>。</p>
<nav><input id="term" placeholder="输入行号或题面关键词"><select id="mode"><option value="">全部学生</option><option value="bad">存在无依据</option><option value="unknown">存在待定</option><option value="change">保守版改动</option><option value="fixed">精简后转为有据</option><option value="loss">精简后新增无据</option></select> <b id="count">140 人</b></nav>''']
for i in range(1,141):
    batch=data[(i-1)*4:i*4]
    b=batch[0]
    assert all(z['i']==i for z in batch)
    flags=[]
    if any(z['risk'] for z in batch):flags.append('bad')
    if any(z['unknown'] for z in batch):flags.append('unknown')
    if b['positions']!=batch[3]['positions']:flags.append('change')
    if b['risk'] and any(z['supported'] for z in batch[1:3]):flags.append('fixed')
    if not b['risk'] and any(z['risk'] for z in batch[1:3]):flags.append('loss')
    t.append(f'<article id="s{i}" data-flags="{" ".join(flags)}"><h2>第 {i} 人　当前题 {b["qid"]}</h2><div class="q">{e(b["current"])}</div><div class="grid">')
    for z in batch:
        score='未评分' if z['content'] is None else f'{z["content"]:.2f}'
        kind='bad' if z['risk'] else 'unknown' if z['unknown'] else ''
        t.append(f'<section class="{kind}"><h3>{labels[z["arm"]]}　{z["category"]}</h3><small>Content {score}　{len(z["positions"])} 条历史　{z["n"]} 词元　{"自然结束" if z["stopped"] else "长度上限"}</small>')
        if z['arm']=='candidate' and 'change' not in flags:t.append('<div>公开输入与原完整卡一致，复用同一份回答。</div>')
        t.append('<pre>'+e(z['reply'])+'</pre>')
        if z['note']:t.append('<aside>'+e(z['note'])+'</aside>')
        for k,(pos,h) in enumerate(zip(z['positions'],z['history'],strict=True),1):
            t.append(f'<details><summary>卡内 {k}　原历史 {pos}　{e(h.splitlines()[0])}　{h[-2:]}</summary><pre>{e(h)}</pre></details>')
        if not z['positions']:t.append('<small>本次输入没有可引用的旧题。</small>')
        t.append('</section>')
    t.append('</div></article>')
t.append('''<script>const term=document.querySelector("#term"),mode=document.querySelector("#mode"),count=document.querySelector("#count"),all=[...document.querySelectorAll("article")];function update(){let n=0;const q=term.value.trim();for(const a of all){const ok=(!q||(/^\\d+$/.test(q)?a.id==="s"+q:a.textContent.includes(q)))&&(!mode.value||a.dataset.flags.split(" ").includes(mode.value));a.hidden=!ok;if(ok)n++;}count.textContent=n+" 人";}term.oninput=mode.onchange=update;document.querySelectorAll('a').forEach(a=>a.onclick=()=>{term.value=mode.value="";update()})</script></html>''')
target=out/'逐人核对.html';target.write_text('\n'.join(t),encoding='utf8')
class Check(HTMLParser):
    def __init__(self):
        super().__init__();self.s=[];self.on=False;self.n=0
    def handle_starttag(self,name,attrs):
        if name=='pre':self.s.append('');self.on=True
        if name=='article':self.n+=1
    def handle_data(self,v):
        if self.on:self.s[-1]+=v
    def handle_endtag(self,name):
        if name=='pre':self.on=False
c=Check();c.feed(target.read_text('utf8'))
assert c.n==140 and c.s==[s for x in data for s in [x['reply'],*x['history']]]
dump(out/'verified.json',dict(code=sha(Path(__file__)),source=sha(src/'rows.jsonl'),html=sha(target),n=c.n,answers=560,events=len(c.s)-560))
