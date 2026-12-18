"""Compare four unedited outputs. Include exact training slices in a separate block."""
from .plan import *
from ..tutor_repair.task import split,H,q
import html,re
def run(o):
    o.mkdir()
    b=o.parent
    tr=rows(b/'cycle01_in/train.jsonl')
    src=[b.parent/'tutor_transfer_20261216_r1/phase03/result/live_train.jsonl']+[b/f'cycle0{j}/result/live_train.jsonl' for j in (1,2,3)]
    items=rows(b/'exposure01/items.jsonl')
    h=html.escape
    def pre(v):return '<pre>'+h(v)+'</pre>'
    parts=['''<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>三轮真实生成与训练材料</title><style>body{margin:30px auto;max-width:1100px;width:94%;background:#f4f5f1;color:#182f40;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}span{color:#216358}nav{background:#f4f5f1;position:sticky;top:0;padding:10px}a{display:inline-block;margin:2px 6px;color:#146753}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}article{display:grid;grid-template-columns:1fr 1fr;gap:12px}section,details{padding:16px;background:white;border:1px solid #dae3df;border-radius:12px;margin-bottom:12px}summary{cursor:pointer}del{color:#962d14;background:#ffebe5}mark{background:#d9f7ea}h2{scroll-margin-top:150px}h1{font-size:25px}@media(max-width:780px){article{display:block}nav{position:static}}</style>
    <span>LongTutor　/　7B 训练记录　/　反馈池 34 人</span><h1>导师在哪一轮改对了，后来有没有再犯错？</h1>
    <p>四份均为整稿原文。训练材料单独列出，删除线标出核定的问题片段，绿色标出有直接梯度的后文。训练前缀保留原字。部分旧稿会在后续轮次回放。</p>''']
    people={t['i']:t for t in tr if t['role'] in ['studentA','studentB']}
    order=sorted(people,key=lambda i:([110,149,102,165,220].index(i) if i in [110,149,102,165,220] else 5,i))
    parts.append('<nav>'+''.join(f'<a href="#u{i}">{i}</a>' for i in order)+'</nav>')
    outputs=[{t['i']:r for t,r in zip(tr,rows(f),strict=True)} for f in src]
    seq={j:read(b/f'cycle0{j}_in/live.json') for j in [1,2,3]}
    for i in order:
        t=people[i]
        parts.append(f'<h2 id="u{i}">学生 {i}</h2><section>'+pre(split(t)[0])+'</section>')
        refs=set()
        parts.append('<article>')
        for j,d in enumerate(outputs):
            r=d[i];assert r['prompt']==t['prompt'] and r['id']==t['id']
            title=['起点','第一轮后','第二轮后','第三轮后'][j]
            refs.update(re.findall(r'\[(\d+)\]',r['content']))
            trained=any(x['i']==i for x in seq.get(j,[]))
            parts.append(f'<section><b>{title}</b>'+('　<span>本轮受训</span>' if trained else '')+pre(r['content'])+'</section>')
        parts.append('</article>')
        for j in seq:
            for x in seq[j]:
                if x['i']!=i:continue
                rec=next(v for v in items if v['i']==i and v['k']==j)
                parts.append(f'<details open><summary>第 {j} 轮训练　来源 {x["origin"]}　生成到达 {rec["reached"]} / {rec["words"]} 个相同前缀位置</summary><pre>'+h(x['x'])+'<del>'+h(x['b'])+'</del><mark>'+h(x['y'])+'</mark></pre></details>')
        parts.append('<details><summary>查引用的历史题</summary>'+''.join(pre(x) for x in split(t)[1][H] if q(x) in refs)+'</details>')
    dest=o/'三轮原稿.html'
    dest.write_text(''.join(parts)+'</html>',encoding='utf8')
    assert len(people)==34 and dest.read_text(encoding='utf8').count('<mark>')==18
    write(o/'receipt.json',dict(sha=digest(dest),source=[digest(f) for f in src]))
if __name__=='__main__':run(Path(sys.argv[1]))
