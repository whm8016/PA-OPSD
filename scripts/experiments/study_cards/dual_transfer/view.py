"""Offline 15-pair chart and collapsible original drafts behind every switch."""
from html import escape as esc
from .audit import *
def run(out):
    out.mkdir()
    for path in ['source01','audit02','score02','freeze01']:verify(BASE/path)
    pairs=read(BASE/'source01/pairs.jsonl')
    labels=dict(zip(NAMES,['联合 42','教师对照','证据监督','重复原卡','定点换序','换序 SFT','一致性']))
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>换一批讲解，数学分还能挑出好回答吗？</title>
    <style>*{box-sizing:border-box}body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1120px;padding:20px;margin:auto;background:#f5f7f6;color:#183944}h1{font-size:clamp(24px,3vw,36px)}h2{font-size:21px}small{color:#56707c}a{color:#00695f}b{color:#087166}
    .chart,details{background:white;padding:12px 18px;margin:9px 0;border-radius:10px;border:1px solid #dae4df}.chart{overflow:auto}table{border-collapse:collapse;width:100%;min-width:610px}th,td{padding:4px 8px;border-bottom:1px solid #e8eeec;font-variant-numeric:tabular-nums;text-align:left}
    i{position:relative;display:inline-block;height:12px;width:90px;margin-right:10px;background:linear-gradient(to right,#edf3f2 49%,#789 49%,#789 50%,#edf3f2 50%)}em{display:block;position:absolute;height:100%}summary{cursor:pointer;font-weight:bold}.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}section{background:#f3f7f5;padding:13px}h3{font-size:16px;margin:0}.loss{color:#983d22}.refs{color:#557581} @media(max-width:700px){.cols{display:block}section{margin-top:8px}}</style>
    <body><small>LONGTUTOR　/　开发集探索　/　2026.12.16</small><h1>换一批讲解，数学分还能挑出好回答吗？</h1>
    <p>在 86 名纯文字题学生中，逐人用数学分选稿，比保持同样来源比例、随机分配稿件平均高 <b>0.104 至 0.130 分</b>。按 63 道题重抽的 95% 区间为 0.051 至 0.187。这个比较没有把联合 42 放进备选池。</p>
    <div class="chart"><h2>各来源组合的 Content 均分差</h2>
    <p>下表每行只保留两稿都有分的学生，按该行重新计算来源比例。竖线为零，绿色向右表示优势，红色向左表示下降。每人多次出现，各行不能当作独立试验。</p>
    <table><thead><tr><th>两个来源</th><th>人数</th><th>按数学选</th><th>按教学选</th><th>取短稿</th></tr></thead><tbody>''']
    def bar(x):
        w=min(50,abs(x)*150)
        color='#08776a' if x>=0 else '#bc5839'
        return f'<td><i><em style="width:{w:.2f}%;left:{50 if x>=0 else 50-w:.2f}%;background:{color}"></em></i>{x:+.3f}</td>'
    for r in sorted(pairs,key=lambda r:-r['math']):
        html.append(f"<tr><td>{labels[r['left']]} × {labels[r['right']]}</td><td>{r['n']}</td>"+''.join(bar(r[k]) for k in ('math','ped','short'))+'</tr>')
    html.append('''</tbody></table></div><h2>回到原联合 42，逐人看两阶段规则实际换了什么</h2>
    <p>140 人中有 48 人至少一次换稿。每人轮流去掉六个备选中的一个。展开可查看原稿及实际选中过的其他稿件。每份正文只列一次，未切换的轮次保留原稿。数字是原始读数，不能跨模型比较。<a href="../结果.md">完整结果</a></p>''')
    n=0;total=0
    for r,z,s in zip(read(BASE/'pack01/all.jsonl'),read(BASE/'freeze01/choices.jsonl'),read(BASE/'score02/receipt.jsonl'),strict=True):
        assert r['id']==z['id']==s['id']
        picks=[z['use'][k]['choice']['on_ped'] for k in MAIN]
        changed=sum(i!=0 for i in picks)
        if not changed:continue
        n+=1;total+=changed
        lower=sum(z['math'][i]<z['math'][0] for i in picks)
        html.append(f"""<details><summary>{r['j']+1:03d} 号　题 {r['qid']}　换稿 {changed}/6　<span class="{'loss' if lower else 'refs'}">数学分降低 {lower} 次</span></summary>
        <pre>{esc(r['question'])}</pre><div class="cols">""")
        for i in sorted(set([0,*picks])):
            v=grade(s['scores'][i])
            grade0='缺分' if v is None else f'{v:.2f}'
            ref='、'.join(z['flags'][i]['refs']) or '无'
            html.append(f"""<section><h3>{labels[NAMES[i]]} · 采用 {picks.count(i)} 次 · Content {grade0}</h3>
            <small>数学 {z['math'][i]:+.3f}　教学 {z['ped'][i]:+.3f}　引用 {esc(ref)}</small><pre>{esc(r['texts'][i])}</pre></section>""")
        html.append('</div></details>')
    assert (n,total)==(48,265)
    f=out/'来源与原稿.html'
    f.write_text(''.join(html)+'</body></html>',encoding='utf8')
    save(out/'done.json',dict(code=sha(Path(__file__)),n=n,changes=total,hashes={f.name:sha(f)}))
    print(n,total)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
