"""Read-only, local five-way review after unblinding."""
import html,sys,json
from pathlib import Path
from ..tutor_handoff.pack import G,rows,load,dump,digest
from .panel import ARMS
from tokenizers import Tokenizer

def render(root,src,review,out):
    out.mkdir()
    v=load(review/'results.json')
    assert v['n']==86
    source=root/'check_full03'
    table=load(source/'results.json')['summary']
    audits={(r['j'],r['arm']):r for r in rows(review/'records.jsonl')}
    extra={(r['j'],r['arm']):r for r in rows(source/'branches.jsonl')}
    assert len(audits)==86*5 and len(extra)==140*4
    cards=rows(G.parent/'panel01/inputs/dev.jsonl')
    gen={k:rows(source/'generated'/f'{k}.jsonl') for k in ARMS}
    lock=load(source/'generated/done.json')
    assert all(digest(source/'generated'/f'{k}.jsonl')==lock[k] for k in ARMS)
    draft={x['j']:x for x in rows(root.parent/'tutor_replay_20261216_r1/input01/dev.jsonl')}
    assert len(draft)==38
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    esc=html.escape
    fmt={'P':'有效步骤','E':'明确错误','U':'无法判断'}
    cols=dict(base='父代',ce='修正 CE',fixed='冻结选错',live='逐轮选错',both='两错各半 · 追加')
    def cel(i,arm):
        r=gen[arm][i-1];z=audits.get((i,arm));b=extra.get((i,arm))
        desc='有图，未判数学' if not z else fmt[z['tag'][0]]+(' · 给答案' if z['direct'] else '')
        hint='' if z is None else esc(z['reason'])
        detail=''
        if b:
            a=b['observed']
            if a:
                k,t=a
                before=gen['base'][i-1]['tokens'][k]
                norm=lambda x:repr(tok.decode([x],skip_special_tokens=False)) if x is not None else '结束'
                detail=f'第 {k+1} 词元　{esc(norm(before))} → {esc(norm(t))}　'+('固定偏置能复现' if b['first']['bias']==a else '固定偏置未复现')
            else:detail='与父代全部词元一致'
        return f"""<section><div><strong>{cols[arm]}</strong>　<b class="{z['tag'][0] if z else 'U'}">{desc}</b>　{hint}</div>
        <p>{esc(r['content']) or '〔空〕'}</p><small>{len(r['tokens'])} / 192　{detail}</small></section>"""
    s=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LongTutor · 同题五组实录</title>
<style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#1b3238;background:#f5f5f0;max-width:1120px;margin:32px auto;padding:0 20px}h1{font-size:29px}h2{font-size:19px}small,summary{color:#526873}summary,button{cursor:pointer}p{white-space:pre-wrap;overflow-wrap:anywhere}table{width:100%;border-collapse:collapse;text-align:left}td,th{border-bottom:1px solid #ccd8d8;padding:6px}nav{position:sticky;top:0;background:#183638;color:white;padding:10px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}select,button{font-size:15px;background:white;padding:6px;border:none;border-radius:4px}section,details{padding:15px;background:white;border:1px solid #d8dfdd;margin:12px 0;border-radius:8px}article[hidden]{display:none}.E{color:#a53420}.P{color:#006154}.U{color:#605870}section>div{background:#edf1f2;padding:6px}section strong{display:inline-block;min-width:125px}b{font-size:14px}</style>
<h1>同一份学情，五个导师怎么教？</h1>
<p>LongTutor 开发集 140 人，Qwen2.5-7B 联合 42。五组都只看公开题面、可见学情与同一预测诊断。表内每组限 86 人无图题，直接给答案可以与错误或有效步骤重叠。Codex 单人隐藏组名核算，未做新一轮 Content 评分。</p>
<table><tr><th>方法</th><th>明确错误</th><th>无法判断</th><th>有效且没给答案</th><th>给答案</th><th>达到上限</th></tr>''']
    for name in ARMS:
        t=v['totals'][name]
        s.append('<tr><td>'+cols[name]+'</td>'+''.join(f'<td>{t[k]}</td>' for k in ('error','unknown','useful','direct','cap'))+'</tr>')
    s.append('''</table><p>下面标出各组首次改变的词元。固定偏置为所有题加同一个词表向量。复现仅指第一次改变的位置和词元都相同。单个词元可能只包含半个汉字，正文按完整序列解码。</p>
<nav><select id="scope"><option value="all">全部 140 人</option><option value="old">原判 38 份错误</option><option value="changed">逐轮与冻结正文不同</option><option value="up">父代有错，逐轮有有效步骤且没给答案</option><option value="down">父代无明确错，逐轮出错</option></select>
<button id="last">上一份</button><select id="sel"></select><button id="next">下一份</button><span id="number"></span></nav>''')
    for i,c in enumerate(cards,1):
        a=audits.get((i,'base'));b=audits.get((i,'live'))
        flags=['all']
        if i in draft:flags+=['old']
        if gen['fixed'][i-1]['content']!=gen['live'][i-1]['content']:flags+=['changed']
        if a and a['error'] and b['useful']:flags+=['up']
        if a and not a['error'] and b['error']:flags+=['down']
        raw=c['public'][1]['content']
        q=raw.split('\n知识点:')[0]
        s.append(f"""<article hidden data-tags="{' '.join(flags)}" data-num="{i}" data-label="{i} · 题 {esc(q.splitlines()[1])}">
         <h2>开发序号 {i}</h2><p>{esc(q)}</p><details><summary>查看同一份公开输入</summary><p>{esc(raw)}</p></details>""")
        if i in draft:
            new,word=draft[i]['texts'][1:]
            s.append(f'<details><summary>已存档的作者修正与保错稿，均未放进生成提示</summary>修正<p>{esc(new)}</p>保错改述<p>{esc(word)}</p></details>')
        s.extend(cel(i,k) for k in ARMS)
        s.append('</article>')
    s.append('''<script>
const $=id=>document.getElementById(id), S=$('sel'), nodes=Array.from(document.querySelectorAll('article'));
function show(){nodes.forEach(x=>x.hidden=x.dataset.num!==S.value);$('number').textContent=S.options.length+' 份';}
function subset(){S.replaceChildren();nodes.filter(a=>a.dataset.tags.split(' ').includes($('scope').value)).forEach(x=>S.add(new Option(x.dataset.label,x.dataset.num)));show()}
function go(n){if(S.length){S.selectedIndex=(S.selectedIndex+n+S.length)%S.length;show();document.querySelector('nav').scrollIntoView()}}
S.onchange=show;$('scope').onchange=subset;$('last').onclick=()=>go(-1);$('next').onclick=()=>go(1);subset();S.value='52';show()
</script></html>''')
    f=out/'五组原文.html';f.write_text('\n'.join(s),'utf8')
    assert len(cards)==140 and f.read_text('utf8').count('<section>')==700
    dump(out/'receipt.json',dict(sha=digest(f),review=digest(review/'results.json'),entry=digest(Path(__file__)),source=digest(src/'lock.json')))
if __name__=='__main__':
    p=Path(sys.argv[1]);render(p,p/sys.argv[3],p/sys.argv[4],p/sys.argv[2])
