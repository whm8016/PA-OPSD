"""Interactive, offline, no external assets. P/E contrasts only."""
import sys
from html import escape as esc
from .transfer import CONDITIONS,BASE,BRIDGE,PACK,read,load,verify,save,digest,sha,Path,vector
from collections import Counter

STYLE="""
*{box-sizing:border-box}body{margin:0 auto;padding:30px 18px 60px;max-width:1120px;font:16px/1.7 'Microsoft YaHei',sans-serif;color:#18343a;background:#f3f6f4}
h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:8px 0}header{margin-bottom:18px}
small,footer{color:#546971}b,h3{color:#00675e}h3{font-size:17px;margin:0}
details{background:white;border:1px solid #dbe4e2;margin:9px 0;border-radius:10px}
summary{cursor:pointer;padding:14px;font-weight:600}summary:hover{background:#edf7f4}
em{font-style:normal;float:right;font-variant-numeric:tabular-nums}
.bad,.neg{color:#a04520}article{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px}
section{border:1px solid #dae4e2;border-radius:8px;padding:15px;min-width:0}section.pick{background:#f2f9f7;border-color:#4a9c90}
p{margin:8px 0}pre{white-space:pre-wrap;word-break:break-word;font:inherit;line-height:1.8;margin:10px 0 0}
aside{background:#f6f7f9;padding:12px 15px;overflow-wrap:anywhere}label{display:inline-block;background:#e0e8e7;cursor:pointer;padding:5px 13px;margin:0 4px 8px 0;border-radius:24px}
input{position:absolute;opacity:0}input:checked+label{background:#145f57;color:white}input:focus-visible+label{outline:3px solid #e29b42}
@media(max-width:740px){article{grid-template-columns:1fr}em{float:none;display:block}}
"""
def run(out):
    out.mkdir()
    src=BASE/'transfer_score01'
    verify(src)
    pub=read(PACK/'public.jsonl')
    info=read(BASE/'encode01/dev/input.jsonl')[::6]
    labels={r['i']:r for r in load(BRIDGE/'final_math01/labels.json')}
    raw={a:read(BRIDGE/a/'responses.jsonl') for m,arms in CONDITIONS.items() if m!='old' for a in arms}
    rated={k:read(src/(k+'.jsonl')) for k in ('old','hint')}
    cards=[];count=Counter()
    for r in read(src/'review.jsonl'):
        if set(r.get('tags',[]))!={'P','E'}:continue
        j=r['j'];m=r['mode'];arms=CONDITIONS[m];chosen=r['choice']['last']
        label={'old':'旧提示','hint':'具体备课','blank':'空提示'}[m]
        vs=[vector(rated[m][j]['scores'][a]) if m in rated else None for a in arms]
        good=r['tags'].index('P')
        state=['all',m,'hit' if chosen==good else 'miss']
        if any(x is None for x in vs):caption='无配对分' if m!='blank' else '未评分'
        else:
            delta=vs[good][4]-vs[1-good][4]
            state.append('neg' if delta<0 else 'tie' if delta==0 else 'pos')
            caption=f'可用稿相对错稿 {delta:+.2f}'
        count.update(state)
        verdict='选中可用稿' if chosen==good else '选中错稿'
        sections=[]
        for i,a in enumerate(arms):
            text=pub[j]['texts'][i+2] if m=='old' else raw[a][j]['content']
            t=labels[j]['arms'][a];v=vs[i]
            assert t['hash']==digest(text)==r['hashes'][i] and t['label']==r['tags'][i]
            title=['联合 314','继续 SFT 314'][i]+('　✓ 末步选中' if i==chosen else '')
            score='未评分' if m=='blank' else '原评分缺失' if v is None else f'均分 {v[4]:.2f}　四维 '+ ' / '.join(f'{x:g}' for x in v[:4])
            tag='可用' if i==good else '明确错'
            refs='、'.join(map(str,r['refs'][i])) or '无'
            sections.append(f"""<section class="{'pick' if chosen==i else ''}"><h3>{title}</h3>
            <p class="{'bad' if i!=good else ''}">{tag} · {esc(t['note'])}</p>
            <small>{score}<br>最后一步 {r['scores']['last'][i]:+.3f}　异题引用 {esc(refs)}</small><pre>{esc(text)}</pre></section>""")
        cards.append(f"""<details class="{' '.join('f'+x for x in state)}"><summary>
        {label}　{j+1:03d} 号 · 题 {esc(r['qid'])}　{verdict}<em class="{'neg' if 'neg' in state else ''}">{caption}</em></summary>
        <aside>{esc(info[j]['question'])}</aside><article>{''.join(sections)}</article></details>""")
    assert len(cards)==78 and (count['neg'],count['pos'],count['tie'])==(8,37,3)
    names=dict(all='全部',old='旧提示',hint='具体备课',blank='空提示',miss='末步选错',neg='可用稿分低',tie='两稿同分',pos='可用稿分高')
    css=''.join(f'#{k}:checked~main details:not(.f{k}){{display:none}}' for k in names)
    menu=''.join(f'<input type="radio" name="view" id="{k}" {"checked" if k=="all" else ""}><label for="{k}">{v} · {count[k]}</label>' for k,v in names.items())
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>数学判断与教学评分 · 逐稿对照</title><style>{STYLE}{css}</style><body>
    <header><small>LONGTUTOR　/　开发集　·　2026.12.16　/　种子 314</small><h1>数学更可靠，教学分也更高吗？</h1>
    <p>在双方有分的 48 对中，可用稿 <b>37 次得分更高</b>，3 次持平，8 次更低。具体备课另有 1 对缺分。空提示没有评分。不同提示可能来自同一学生。</p>
    <p>只展示一份有可执行步骤且无明确数学错误、另一份明确有错的原稿。点开行查看原文和旧审核备注。浅绿色标出过程模型最后一步选中的回答。正文保留原始公式和截断。</p>
    <small>四维依次为历史、策略、连贯、理解。分数来自旧回执，末步值是过程模型原始分。编号为开发集行号。<a href="../结果.md">完整结果</a></small></header>
    {menu}<main>{''.join(cards)}</main><footer>仅供本地研究复核　·　选择器未读取审核标签或评分</footer></body></html>"""
    path=out/'逐稿对照.html'
    path.write_text(page,encoding='utf8')
    save(out/'done.json',dict(count=dict(count),source=sha(src/'done.json'),code=sha(Path(__file__)),html=sha(path)))
    print(count)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
