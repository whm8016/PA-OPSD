"""Attach the local review to actual card positions, raw text and original records."""
from .common import *
from collections import Counter
import html,sys,re
out=Path(sys.argv[1]);r=out.parent;review=r/'review01'
source=rows(r/'release01/review.jsonl')
marks=(review/'marks.txt').read_text(encoding='utf8').strip().splitlines()
assert len(source)==len(marks)==140
score=rows(r/'score01/results.jsonl')
codes=dict(R='正误相反',P='错答被表扬',Q='旧题条件不符',X='卡上无此记录',T='时间无据',M='代述解法',C='推测错因',K='推断能力',U='待定',D='代答风险',W='教学复核',J='泛称')
errors=set('RPQXTMCK')
dump(out/'config.json',dict(review=sha(review/'marks.txt'),source=sha(r/'release01/review.jsonl'),entry=sha(Path(__file__)),api=0))
tot=Counter();events=[];details=[]
def esc(x):return html.escape(str(x))
for i,(t,line,g) in enumerate(zip(source,marks,score,strict=True),1):
    assert g['id']==t['id']
    pieces=line.split(' ',2)
    assert int(pieces[0])==t['i']==i
    code=pieces[1];why=pieces[2] if len(pieces)>2 else ''
    z=re.fullmatch(r'([NH])([0-6]*)([RPQXTMCKUDWJ]*)',code)
    assert z and not set(z[3])-set(codes),line
    js=list(map(int,z[2]))
    past=z[1]=='H';issue=bool(set(z[3])&errors)
    assert bool(js)==past and all(j<=len(t['history']) for j in js),line
    if issue:assert why and past,line
    undecided='U' in z[3]
    tot.update(n=1,past=past,error=issue,uncertain=undecided and not issue,supported=past and not undecided and not issue,
        no_history=not past,empty_card=not t['positions'],salute=t['content'].startswith('小同学'),
        first=1 in js,only_supplement=bool(js) and min(js)>2,capped=t['stopped']==False)
    tot.update(set(z[3]))
    vals=g['result'].get('scores')
    avg=sum(vals[k] for k in ('history_score','strategy_score','coherence_score','comprehension_score'))/4 if vals else None
    tags=[codes[k] for k in z[3]]
    category='无依据' if issue else '待定' if undecided else '可支持' if past else '未引用'
    events.append(dict(**t,code=code,note=why,category=category,selected=[t['positions'][j-1] for j in js if j],scores=vals))
    hist=''.join(f'<details {"open" if j in js else ""}><summary>卡片第 {j} 条 · 原历史第 {pos} 条 · {esc(s.splitlines()[0])} · {esc(s.splitlines()[-1])}</summary><pre>{esc(s)}</pre></details>' for j,(s,pos) in enumerate(zip(t['history'],t['positions'],strict=True),1))
    details.append(f"""<article data-category="{category}" data-index="{i}" data-extra="{z[3]}{'L' if not t['stopped'] else ''}"><b>第 {i} 人　{category}　{esc(' · '.join(tags))}</b><small>四维均分 {avg if avg!=None else '缺评'}　{t['n']} 词元　{'自然结束' if t['stopped'] else '达到上限'}</small><pre>{esc(t['current'])}</pre><div>{esc(t['content'])}</div><p>{esc(why)}</p>{hist or '卡片未展示旧题'}</article>""")
dump(out/'counts.json',dict(tot));save(out/'annotated.jsonl',events)
head="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>SFT420 首答核对</title>
<style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;background:#f3f5f6;color:#183142;max-width:1000px;margin:0 auto;padding:1rem}article{padding:1.4rem;background:white;margin:1.2rem 0;border:1px solid #dae3eb;border-radius:12px}nav{background:#164355;color:white;position:sticky;top:0;padding:12px}b{color:#107360}small{float:right}article[data-category=无依据] b,p{color:#9a3a28}pre,div{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}pre{background:#edf4f5;padding:10px}summary{cursor:pointer}select,input{font:inherit;max-width:49%}</style>"""
head+=f"""<h1>SFT420 · 140 人首答证据</h1>按真实可见卡片核对。个人历史陈述 {tot['past']} 人，至少一处无依据 {tot['error']} 人，另有 {tot['uncertain']} 人待定。记录按卡片实际顺序展示。由 Codex 复核，未由教师仲裁。数学和代答标记仅作提示。
<nav><select id="filter"><option value="">全部</option><option>无依据</option><option>待定</option><option>可支持</option><option>未引用</option><option value="W">教学复核</option><option value="L">达到上限</option></select> <input placeholder="序号或关键词" id="term"> <span id="total">140 / 140</span></nav>"""
tail="""<script>let f=document.querySelector('#filter'),q=document.querySelector('#term');function show(){let n=0;for(let a of document.querySelectorAll('article')){let x=a.dataset,t=q.value.trim();a.hidden=!((!f.value||x.category===f.value||x.extra.includes(f.value))&&(!t||(/^\\d+$/.test(t)?x.index===t:a.textContent.includes(t))));if(!a.hidden)n++}document.querySelector('#total').textContent=n+' / 140'}f.onchange=q.oninput=show</script></html>"""
(out/'首答证据核对.html').write_text(head+''.join(details)+tail,encoding='utf8')
print(tot)
