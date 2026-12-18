"""Standalone local audit of causal token and external ID, on all 140 rows."""
from pathlib import Path
from collections import Counter
import sys,html,json
from tokenizers import Tokenizer
from ..tutor_handoff.pack import G,load,dump,rows,digest,write
from ..tutor_repair.task import status,split,q
from ..tutor_replay.joint_eval import diverge
def run(root,out):
    out.mkdir()
    check=root/'check_full'
    gen=check/'generated'
    meta=load(check/'results.json')
    assert meta['source']==digest(root/'full/verified.json')
    info=rows(G.parent/'panel01/inputs/dev.jsonl')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    src={k:rows(gen/f'{k}.jsonl') for k in ['live','base','skip7','skip8']}
    assert all(digest(gen/f'{k}.jsonl')==v for k,v in load(gen/'done.json').items())
    obs={(x['j'],x['arm']):x for x in rows(check/'diff.jsonl')}
    ref=load(check/'citations/metrics.json')
    fmt={'base':'父代','live':'逐轮选错','skip7':'写题号时撤回 7 的增量','skip8':'写题号时撤回 8 的增量'}
    esc=html.escape
    body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>引用题号时改变一个数字</title>
<style>body{background:#f7f6f0;color:#10292c;max-width:1080px;font:16px/1.65 "Microsoft YaHei",sans-serif;margin:2rem auto;padding:0 1rem}header{background:#153f42;color:white;padding:1rem 1.5rem;margin-bottom:1rem}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.4rem;border-bottom:1px solid #b5c3c7}details{background:white;border:1px solid #e0e5e5;margin:.65rem 0;padding:1rem}nav{background:#f7f6f0;position:sticky;top:0;padding:1rem 0}button{padding:.4rem .85rem;font:inherit;cursor:pointer;border:1px solid #52777c;background:white}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}small{color:#47646a}.bad{color:#ab311b}.ok{color:#066855}.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:1rem}section{padding:0 1rem;background:#f3f6f6}</style>
<header><h1>训练数学纠错，为什么会改到旧题编号？</h1>同一批 140 份学情，同一份逐轮训练权重。只在生成左方括号和后续数字时，将一个数字的分数恢复到增加纠错层之前的值。没有禁用数字，也没有把正确题号填回去。</header>
<table><tr><th>条件</th><th>首引越界 /140</th><th>首引正确 /134</th><th>没引用 /140</th></tr>''']
    for k in fmt:
        s=ref['groups'][k]
        body.append(f"<tr><td>{fmt[k]}</td><td>{s['first_out']}</td><td>{s['hit']}</td><td>{s['silent']}</td></tr>")
    body.append('''</table><p>越界指首个非当前题的方括号编号不在可见历史。正确指编号属于严格在先、记录为正确且没有正误冲突的题。只有 134 人存在这种历史。点击任一行核对，标出的分数是应用生成器重复惩罚前的原始值。实验在看过数据后追加，仅检验引用。</p><nav>筛选撤回 7 后的变化　<button onclick="pick('all')">全部</button> <button onclick="pick('repair')">越界转正确</button> <button onclick="pick('loss')">正确转未中</button> <button onclick="pick('remains')">仍越界</button> <button onclick="pick('flip')">正文变化</button>　<span id="ct"></span></nav>''')
    transitions=[];states={}
    for j,c in enumerate(info,1):
        pred={k:r[j-1] for k,r in src.items()}
        st={k:status(c,x['content']) for k,x in pred.items()}
        def result(k):
            s=st[k]
            return '未引' if s['silent'] else '越界' if s['first_out'] else '正确' if s['hit'] else '其他'
        for k,x in st.items():
            x['first_out']=bool(x['first'] and x['first'] not in {q(t) for t in split(c)[1]['可引用历史']})
        flags=['all']
        if result('live')=='越界' and result('skip7')=='正确':flags.append('repair')
        if result('live')=='正确' and result('skip7')!='正确':flags.append('loss')
        if result('live')==result('skip7')=='越界':flags.append('remains')
        if pred['live']['content']!=pred['skip7']['content']:flags.append('flip')
        def show(k):
            col='ok' if result(k)=='正确' else 'bad' if result(k)=='越界' else 'plain'
            return f"""<b class="{col}">{st[k]['first'] or '—'} {result(k)}</b>"""
        states[j]={k:result(k) for k in fmt}
        main=esc(split(c)[0].split('\n知识点:')[0])
        body.append(f"""<details data-f="{' '.join(flags)}"><summary>序号 {j}　题 {q(split(c)[0])}　逐轮 {show('live')}　→　撤回 7 后 {show('skip7')}　·　撤回 8 后 {show('skip8')}</summary>
        <pre>{main}</pre><details><summary>完整公开输入</summary><pre>{esc(c['public'][1]['content'])}</pre></details><div class="cols">""")
        for k,r in pred.items():
            detail=''
            if k.startswith('skip'):
                x=obs[j,k]
                if x['event']:
                    a,b,before,after=x['event'];pos=x['at']
                    assert pos==diverge(pred['live']['tokens'],r['tokens'])
                    pair=[esc(tok.decode([y],skip_special_tokens=False)) for y in [before,after]]
                    detail=f"第 {pos+1} 词元由 {pair[0]} 改为 {pair[1]}，数字 {k[-1]} 分数由 {b:.3f} 回到 {a:.3f}。"
                else:detail='与逐轮组词元完全相同。'
                transitions.append(dict(j=j,arm=k,source=result('live'),target=result(k),old=st['live']['first'],new=st[k]['first'],at=x['at'],note=detail))
            body.append(f"<section><h3>{fmt[k]}　{show(k)}</h3><small>{detail}</small><pre>{esc(r['content'])}</pre></section>")
        body.append('</div></details>')
    body.append('''<script>function pick(k){let n=0;for(const d of document.querySelectorAll('details[data-f]')){d.hidden=!d.dataset.f.split(' ').includes(k);d.open=false;if(!d.hidden)n++}document.getElementById('ct').textContent=n+' 份'}pick('all')</script></html>''')
    page=out/'单数字干预.html'
    page.write_text('\n'.join(body),'utf8')
    write(out/'transitions.jsonl',transitions)
    stats={}
    for k in ['skip7','skip8']:
        stats[k]=dict(Counter(r['source']+'→'+r['target'] for r in transitions if r['arm']==k))
    assert len(transitions)==280 and len(states)==140
    for arm in fmt:
        for tag,key in [('越界','first_out'),('正确','hit'),('未引','silent')]:
            assert sum(s[arm]==tag for s in states.values())==ref['groups'][arm][key]
    dump(out/'results.json',dict(source=digest(check/'results.json'),matrix=stats,sha=digest(page),entry=digest(Path(__file__))))
    print(stats)
if __name__=='__main__':
    p=Path(sys.argv[1]);run(p,p/sys.argv[2])
