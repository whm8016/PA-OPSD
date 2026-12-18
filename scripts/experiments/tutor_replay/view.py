"""Static, self-contained comparison of the four deployment runs."""
from pathlib import Path
from html import escape
import sys,re
from ..tutor_handoff.pack import rows,load,digest,dump

def run(root,out):
    out.mkdir()
    cases=rows(root/'free01/checked.jsonl')
    scores=load(root/'free01/result.json')
    arms={'base':'未训练','ce':'局部 CE','fixed':'冻结选择','live':'动态选择'}
    tags={'E':'明确数学错误','P':'有推理，未见数学错','U':'无法判定'}
    order=[118,31]+sorted({x['j'] for x in cases}-{118,31})
    assert len(order)==12 and len(cases)==48
    raw={k:{x['j']:x for x in rows(root/f'gen01/{k}.jsonl')} for k in arms}
    parts=['''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LongTutor · 12 人自由生成对照</title><style>
*{box-sizing:border-box}body{font:16px/1.75 "Microsoft YaHei",sans-serif;color:#152e39;background:#f4f4ee;margin:0 auto;padding:28px 4%;max-width:1240px}h1,h2,h3,p{margin:0 0 .75em}h1{font-size:clamp(23px,4vw,34px)}small{color:#47626f}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 30px}a{color:#12544f;text-decoration:none}nav a{background:#fff;border:1px solid #a9c0bc;border-radius:8px;padding:6px 12px}a:hover{background:#d6ece5}section{border-top:3px solid #205d56;padding:22px 0 36px}section:target h2{color:#056257}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:14px}article{min-width:0;padding:18px;background:white;border-radius:10px;border:1px solid #e0e5e2}h2{font-size:21px}h3{font-size:18px}span{display:inline-block;margin-left:8px;font-size:14px;border-radius:5px;padding:2px 8px}.E{background:#fbe2db;color:#8a3118}.P{background:#d7f2e4;color:#19563e}.U{background:#f6edcf;color:#725621}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;margin:10px 0}footer{color:#4c6572;border-top:1px solid #e0e5e2;padding-top:9px;font-size:14px}summary{cursor:pointer;color:#1c5c57}b{color:#154b43}</style>
<header id="top"><small>LONGTUTOR　/　2026.12.16　/　Qwen2.5-0.5B-Instruct</small>
<h1>少说错话，还是教对了一步？</h1><p>同一位学生，四组都只看题目与公开学情，最多生成 192 个词元。每组均为 12 人。明确错误依次为 <b>7、2、4、5</b> 份，无法判断依次为 <b>4、10、8、7</b> 份。<br>先隐藏组名核对 39 份不同正文，再展开成 48 份。建议宽泛、没有可核查数学推进也计入无法判定。原文保留截断与重复，非官方 Content。</p></header><nav>''']
    parts.extend(f'<a href="#s{i}">第 {i} 人</a>' for i in order)
    parts.append('</nav>')
    for i in order:
        block={x['arm']:x for x in cases if x['j']==i}
        prompt=block['base']['question'].replace('$$','').splitlines()
        parts.append(f'<section id="s{i}"><h2>第 {i} 人　·　题 {escape(prompt[1])}</h2><pre>'+escape('\n'.join(t for t in prompt[2:] if t.strip()))+'</pre><div class="grid">')
        for m,title in arms.items():
            x=block[m];t=x['tag'];y=raw[m][i]
            assert x['text']==y['content']
            note=x['note'] if t!='U' else '缺少可验证的实质推进，或无法确定推理是否适用。'
            parts.append(f'<article><h3>{title}<span class="{t}">{tags[t]}</span></h3><small>盲审稿 {x["idx"]}　·　{len(y["tokens"])} 词元</small><pre>{escape(x["text"])}</pre><footer>{escape(note)}</footer></article>')
        parts.append('</div><a href="#top">↑ 返回目录</a></section>')
    target=out/'自由生成对照.html'
    target.write_text(''.join(parts)+'</html>','utf8')
    dump(out/'manifest.json',dict(html=digest(target),source=digest(root/'free01/checked.jsonl'),entry=digest(Path(__file__))))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2])
