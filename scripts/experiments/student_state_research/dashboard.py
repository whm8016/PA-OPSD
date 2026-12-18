"""Self-contained, aggregate-only research note with a paired-results selector."""
from common import *
import base64,csv,html
from collections import defaultdict
def run(out,tables='tables01',figures='figures02'):
    tbl=source(tables);fig=source(figures);extra=source('rank_decomp01')
    def records(k):
        q=tbl/(k+'.csv')
        checkfile(q,read(tbl/'status.json')['files'][q.name]['sha256'])
        with q.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    key=lambda z:(z['task'],z['cohort'],z['split'])
    observations=records('metrics')
    base={(*key(z),z['model']):z for z in observations}
    effects={(*key(z),z['candidate'],z['control'],z['stat']):z for z in records('comparisons')}
    change={(*key(z),z['intervention']):z for z in records('replacements')}
    menu=[]
    def add(title,task,cohort,desc,comparisons):
        menu.append(dict(title=title,task=task,cohort=cohort,summary=desc,pairs=[s.split('|') for s in comparisons]))
    orig=['总体批次成绩|total|opportunity','原末项历史|tag|tag_opp','完整路径历史|path|path_opp','旧主操作历史|op|op_opp','旧条件历史|cond|cond_opp','旧所求分组历史|goal|goal_opp','原先较强的模型|legacy|total']
    add('历史初答','A','fixed','看见新题时预测这题是否答错。第一行是在题难与练习机会上加入本人批次成绩。其余局部项各自和保留相同题面、练习机会的模型比较。最后一行引用旧实现。',orig)
    add('原同类题再错','B','fixed','只知道刚错的题和严格在先的历史。未来题面、间隔和可观察性没有用作输入。只对观察到首道同末项新簇后题的起点计分。',orig)
    for sub,label in [('all','含重做'),('initial','仅初答'),('repeated','仅重做')]:
        add('真实下一题 · '+label,'next',sub,'只纳入已有过去批次，下一时刻恰好一道题的交互。重做样本少，需同时检查区间。',['总体批次成绩|total|opportunity','再加同题重做记录|retry|total'])
    for sub,label in [('all','全部初答'),('new_coded','有编码的新簇'),('transfer','异情境同所求'),('strict_transfer','换情境且同条件')]:
        add('新结构 · '+label,'A_math',sub,'新结构取自 683 道题。先加题面属性，再加练习机会，随后各项个人成绩分别相对相同机会控制。已看见新题，历史只取不同题簇的更早初答。',
            ['题面结构属性|static|route','接触次数和时间|exposure|static','同操作表现|operation|exposure','同所求表现|same_role|exposure','同条件及所求|same_condition_role|exposure','跨情境表现|transfer|exposure','跨情境也同条件|strict_transfer|exposure','全部局部数学表现|joint|exposure','全部数学模型对旧模型|joint|legacy'])
    for name,label in [('fixed','原终点'),('operation','同操作'),('same_role','再同所求'),('same_condition_role','再同条件'),('transfer','同所求换情境'),('strict_transfer','换情境且同条件')]:
        add('重新配对 · '+label,'B_math',name+'_all','同一批已错起点重新寻找首个合格新题。每条真实后续事件最多记一次。各队列标签不同，请在同一行比较。没有对错兼备的学生时，AUC 留空。',
            ['总体批次成绩|total|opportunity','末项表现|tag|tag_opp','完整路径表现|path|path_opp','同操作表现|operation|exposure','同所求表现|same_role|exposure','同条件及所求|same_condition_role|exposure','全部数学表现|joint|exposure','完整模型对总体基线|joint|total'])
    add('批次行为与语义','A_neural','mean_probability','同一时间只形成一个过去批次，六种模型用三个种子的平均错误概率。AKT 是适应批次的实现。语义来自题干向量，数学通道使用旧表。',['批次 GRU 对静态读出|gru|plain','批次 AKT 对静态读出|akt|plain','AKT 加题干语义|semantic|akt','AKT 加旧数学结构|math|akt','语义模型再加结构|fusion|semantic','融合模型对总体基线|fusion|total','融合模型对旧模型|fusion|legacy'])
    add('同一历史批的表现差','A_within_prior_batch','all','先比较目标静态语义。随后在过往同一批次中，比较本人对相关题和参照题的成绩差。参照组保留同样的练习机会与预估难度。',['静态语义加到总体基线|text|total','静态语义加到题难基线|item|opportunity','近题对远题|semantic|semantic_opp','同路径对不同路径|path|path_opp','同操作对不同操作|operation|operation_opp','同条件所求对其他方向|direction|direction_opp'])
    for task,name in [('A','初答'),('B','再错')]:
        add('个人证据替换 · '+name,task,'fixed','使用原权重，把本人表现与相近能力他人的更早快照、本人同批保总分轮换分别比较。差值按真实减替换计算。下方分母依次是有证据、可换、预测真的改变。',[title+kind+'|'+k+'|'+k+suffix for k,title in [('tag','末项'),('path','路径'),('op','旧操作'),('goal','旧所求')] for suffix,kind in [('_other',' · 换人'),('_rotate',' · 轮换')]])
    sign(out,[tbl/'status.json',fig/'status.json',extra/'status.json',source('handoff_verify03')/'status.json',source('novel_score01')/'status.json',source('novelty01')/'status.json'])
    def num(a):return float(a) if a not in [None,''] else None
    for card in menu:
        pairs=card.pop('pairs')
        for split in ('train','stage','dev'):
            kk=(card['task'],card['cohort'],split)
            rows0=[]
            for label,a,b in pairs:
                v=base[(*kk,a)];ref=base[(*kk,b)]
                first={k:int(v[k]) for k in ('n','people','clusters','errors','within_people')}
                r=dict(label=label,a=a,b=b,source=v['source'])
                for stat,key0 in [('loss','loss'),('auc','within_auc')]:
                    p,q=num(v[key0]),num(ref[key0])
                    if p is None or q is None:
                        r[stat]=None;continue
                    if a=='legacy':
                        x=read(extra/(card['task']+'_'+split+'.json'))['comparators'][stat][a+'-'+b]
                        point=x['point'];lo,hi=x['both']
                    else:
                        x=effects[(*kk,a,b,stat)]
                        point=num(x['point']);lo,hi=num(x['both_low']),num(x['both_high'])
                    assert abs(p-q-point)<1.e-10
                    r[stat]=[q,p,point,lo,hi]
                r['calibration']=[num(v['brier']),num(v['ece10']),num(v['calibration_slope'])]
                if (*kk,b) in change:
                    m=change[(*kk,b)]
                    r['replaced']=[int(m[k]) for k in ['supported','eligible','probability']]
                rows0.append(r)
            card[split]=dict(**first,values=rows0)
    save(out/'summary.json',menu)
    def pic(name):
        path=fig/(name+'.svg');checkfile(path,read(fig/'status.json')['files'][path.name]['sha256'])
        return 'data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()
    text=PAGE.replace('@@MENU@@',json.dumps(menu,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/'))
    for name in ['parts','local','coverage']:text=text.replace('@@'+name+'@@',pic(name))
    assert '@@' not in text and 'sample_id' not in text and 'counter_i' not in text
    (out/'LongTutor_第一路.html').write_text(text,encoding='utf8')
    print(len(menu),'views per split')
PAGE=r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>LongTutor　学生历史能帮我们预测什么</title>
<style>
:root{color-scheme:light;--ink:#142831;--muted:#49616a;--green:#01695d;--rust:#985413;--rule:#cdd9d9;--off:#eff5f4}*{box-sizing:border-box}
body{background:#fff;color:var(--ink);font:16px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}main,header,footer{max-width:1100px;padding:0 32px;margin:auto}header{padding-top:38px}
.eyebrow{font-size:13px;color:var(--green);letter-spacing:.09em;font-weight:700;border-bottom:2px solid var(--ink);padding-bottom:13px}
.eyebrow span{float:right;color:var(--muted);letter-spacing:0;font-weight:500}
h1,h2,h3{line-height:1.4;letter-spacing:-.025em;margin:0 0 14px}h1{font-size:clamp(30px,4.3vw,52px);margin-top:30px}
h2{font-size:clamp(23px,2.7vw,32px);margin-top:0}h2 span{color:var(--green);font-size:.71em;margin-right:14px}h3{font-size:20px}
p{margin:.5em 0 1em}header p{font-size:18px;max-width:920px}strong{color:var(--green)}.small,small,.legend{font-size:14px;color:var(--muted)}section{padding:30px 0;border-top:1px solid var(--rule)}nav,.toolbar,.numbers{display:flex;align-items:center;flex-wrap:wrap;gap:10px 22px}
nav{padding-bottom:26px}a{color:var(--green);text-decoration-thickness:1px;text-underline-offset:4px}img{width:100%;height:auto;display:block;max-width:950px;margin:18px auto}
.toolbar{background:var(--off);padding:16px 18px;gap:13px 20px;border-top:2px solid var(--green)}label{display:grid;font-size:13px;color:#294a4b;font-weight:600;gap:4px}select{line-height:1.5;font-family:inherit;font-size:15px;background:#fff;border:1px solid #96acaf;border-radius:4px;color:var(--ink);padding:7px 9px;max-width:100%}
select:focus-visible{outline:2px solid var(--green)}.numbers{gap:8px 26px;margin:14px 0;font-size:14px;color:var(--muted)}.numbers b{font-size:22px;color:var(--ink);padding-left:5px;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:40px} .tablebox{overflow-x:auto;margin:10px 0 16px}
table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 10px;text-align:right;border-bottom:1px solid #dae2e2}th{background:#f0f5f4;font-size:14px;color:#31464e}
td:first-child,th:first-child{text-align:left}tr:hover td{background:#f4f9f7}td:first-child{font-weight:600}td span{display:block;font-size:12px;color:var(--muted);font-weight:400}
.pos{color:var(--green);font-weight:700}.neg{color:var(--rust);font-weight:700}.callout{border-left:3px solid var(--green);padding:12px 20px;background:#f2f7f6;margin-top:13px}
footer{padding:22px 32px 58px;color:var(--muted);font-size:14px}details{margin:16px 0}summary{cursor:pointer;color:var(--green);font-weight:600}
@media(max-width:720px){header,main,footer{padding-left:16px;padding-right:16px}.grid{display:block}.eyebrow span{float:none;display:block}label:first-child{width:100%}.numbers{gap:5px 14px}th,td{padding:8px;font-size:14px}.toolbar{padding:12px}h1{font-size:29px;text-wrap:balance}h2{text-wrap:balance}nav{gap:6px 14px;font-size:14px}.tablebox{padding-bottom:5px}table tbody td:first-child,table th:first-child{position:sticky;left:0;background:white;max-width:148px;overflow-wrap:anywhere;white-space:normal;box-shadow:2px 0 3px #dbe4e5}table th:first-child{background:#f0f5f4}img{min-width:100%}}
@media print{header{padding-top:0}nav,.toolbar{display:none}img{width:165mm;max-width:100%;break-inside:avoid}section{break-inside:auto}table{font-size:11px}tr,h2{break-after:avoid}header,main,footer{padding:0}body{font-size:12px}section{padding:12px 0}.tablebox{overflow:visible}}
</style></head>

<body>
<header><div class="eyebrow">LONGTUTOR　/　题目数学结构与学生状态<span>第一路　·　2026 年 12 月 18 日</span></div>
<h1>学生的历史能帮我们预测什么？</h1>
<p><strong>能更准地估计一批题会错几道。</strong>在开发组，这部分占个人成绩带来的初答损失改善的 98.5%。知道学生在某种数学操作上的具体对错，尚未稳定改善对新题的预测。建议保留总体批次基线，让数学关系帮助查证历史。</p>
<nav><a href="#read">查配对结果</a><a href="#why">损失和排序</a><a href="#structure">数学关系</a><a href="#history">可用证据</a><a href="#scope">实验边界</a></nav></header>
<main>
<section id="read"><h2><span>01</span>在同一批真实作答上比较</h2>
<div class="toolbar"><label>预测任务或对照<select id="view"></select></label><label>学生组<select id="split"><option value="dev">开发</option><option value="stage">二阶段</option><option value="train">训练折外</option></select></label><label>指标<select id="stat"><option value="loss">按人对数损失　↓</option><option value="auc">人内 AUC　↑</option></select></label></div>
<div id="feedback" aria-live="polite">
<div class="numbers" id="counts"></div>
<p id="explain"></p><div class="tablebox"><table><thead><tr><th>比较项目</th><th>对照</th><th>候选</th><th>候选 − 对照</th><th>双向 95% 区间</th></tr></thead><tbody id="values"></tbody></table></div>
<div class="legend" id="key"></div><div class="small" id="source"></div>
<details id="inspector"><summary>核对校准与替换分母</summary><div class="tablebox"><table><thead><tr><th>候选模型</th><th>Brier ↓</th><th>ECE ↓</th><th>校准斜率</th><th>有证据 / 可换 / 预测改变</th></tr></thead><tbody id="cal"></tbody></table></div>
<p class="small">Brier 为预测概率的均方误差。ECE 按等宽十分箱比较预测和实际错误率，斜率理想值为 1。缺少足够类别或没有替换条件时留空。</p></details>
</div>
<p class="small">再错任务的题簇取自被预测的后题。表中区间固定预测，按学生和题簇交叉重采样 5,000 次。绿色表示区间在改善一侧，棕色表示区间在退化一侧，颜色未做多重比较校正。大部分切片用于解释。候选与对照代码可在明细中回查。</p>
</section>
<section id="why"><h2><span>02</span>估计风险和定位错题是两个问题</h2>
<img src="@@parts@@" alt="个人批次成绩带来的改善中，二阶段 98.8%、开发组 98.5% 来自对批次错题数的估计">
<div class="grid"><div><h3>人内 AUC 为什么下降</h3><p>对同一个人，随机选一对错题和对题，若错题的预测风险更高就记 1，打平记 0.5。开发组共 268,324 对。加入总体批次成绩后，AUC 从 0.7131 变为 0.6998。</p></div>
<div><h3>问题出在跨批比较</h3><p>固定每人的全部题对分母，同批贡献 +0.00005，跨批贡献 −0.01336。模型对一批题共同调整风险时，同批排序保持不变，跨批的先后顺序却可能改变。</p></div></div>
<p class="small">真实下一题另算。只在下一时刻恰好一题且有前序批次时才识别单题顺序。开发组 3,198 次含重做的下一题，损失下降 0.01733，双向区间跨零。只看其中 3,155 次初答，损失下降 0.01998。</p>
</section>
<section id="structure"><h2><span>03</span>把数学关系、条件和所求分开</h2>
<p>7,652 题有 1,235 条完整知识路径。182 题的原末项不在合法叶子集合内。沿五类题面路径审读 875 题，保留 683 题的可用结构。初版训练池中可核数值的 479 题，477 题数值和顺序相符。符号检查只能核实已编码的关系，题意仍需独立复核。</p>
<img src="@@local@@" alt="历史初答中，旧路径、数学局部表现和题干近远成绩差加入后，不确定性区间均包含零">
<div class="callout"><h3>同一名学生的三条证据</h3><p>当前题给年龄差和倍数，问姐姐年龄。过去同一批里，学生做错一道求兔子较大数量的题，做对一道需要回推原书架数量的题。当前错题出现 19 分 12 秒前，学生又做对过这道年龄原题。</p><p>兔子题和年龄题共享差倍关系、条件与所求。书架题还要处理拿走前后的转换。一次整题错误无法定位哪一步出了问题。实际查证应保留此前同题答对的反证。</p></div>
</section>
<section id="history"><h2><span>04</span>多少历史真正能帮助区分学生</h2>
<img src="@@coverage@@" alt="开发组 14232 次初答中只有 29 次在过去同批里能区分同条件同所求的表现，700 个当前错题仅 3 个同时有这类正反证据">
<p>700 个当前错题中，严格同操作、同条件、同所求的 38 条证据分布在 28 人，完整知识路径可以找回全部。开发组历史初答另有 118 次可增加路径找不到的同类证据。涉及 49 人，其中只有 6 人在这批目标上既有答对也有答错。增加这类表现的损失差为 +0.00034，双向区间为 −0.00139 至 +0.00252。</p>
<p>批次版 AKT 加入题干语义后，开发损失从 0.44671 降至 0.44005。再加旧数学结构为 0.44067。加入题干语义的相对改善在两组均未通过同族六项校正，也没有超过简单批次基线。</p>
</section>
<section id="scope"><h2><span>05</span>这轮能交付什么</h2>
<div class="grid"><div><h3>可供第二路调用</h3><p>700 个原始样本逐人回放通过。默认返回总体与近期事实，证据按原始事件查证。题号、样本标识和事件索引由调用程序管理。缺失、反证和未知均保留。</p></div>
<div><h3>仍要另行验证</h3><p>一个整题作答只提供一个观测。当前题按已错筛选，不能用来估计初答概率。未验证个人错因、步骤掌握、教学干预、OPSD 或自进化对学习效果的收益。</p></div></div>
<p class="small">420 人按学生五折生成训练折外预测，二阶段和开发各 140 人。2021 年 1–5 月按月训练。每个输入只使用本人严格过去和训练人严格过去的同伴统计，训练行排除本人。主体比较保留原始毫秒，序列及完整路径重配沿用较保守的整秒统计。已看过公开组，额外切片不作封存验证。题意核查来自单一审阅者。</p>
</section></main><footer>LongTutor　第一路研究回放　·　仅含汇总数据　·　无需联网或输入密钥</footer>
<script>
const menu=@@MENU@@;
const el=id=>document.getElementById(id);
const fmt=(n,d=5)=>n===null?'—':n.toFixed(d).replace('-','−');
const count=x=>x.toLocaleString('en-US');
menu.forEach((card,i)=>el('view').add(new Option(card.title,String(i))));
function update(){
const card=menu[Number(el('view').value)],group=card[el('split').value],metric=el('stat').value,lower=metric==='loss';
el('counts').innerHTML=[['事件',group.n],['学生',group.people],['错误',group.errors],['题簇',group.clusters],['可算人内 AUC',group.within_people]].map(pair=>'<span>'+pair[0]+'<b>'+count(pair[1])+'</b></span>').join('');
el('explain').textContent=card.summary;
el('key').textContent=lower?'按人平均对数损失越低越好。负差值表示候选更好。':'人内 AUC 越高越好。正差值表示候选更好。没有可比正反例时用横线。';
el('source').textContent='原始汇总文件　'+group.values[0].source;
el('values').innerHTML=group.values.map(z=>{
let a=z[metric],cells='<td colspan="4">—</td>';
if(a){let [x,y,d,l,h]=a,k=l!==null&&h!==null?(lower?(h<0?'pos':l>0?'neg':''):(l>0?'pos':h<0?'neg':'')):'';
cells='<td>'+fmt(x)+'</td><td>'+fmt(y)+'</td><td class="'+k+'">'+fmt(d,6)+'</td><td>['+fmt(l,6)+', '+fmt(h,6)+']</td>'}
return '<tr><td>'+z.label+'<span>'+z.a+' − '+z.b+'</span></td>'+cells+'</tr>'
}).join('');
el('cal').innerHTML=group.values.map(r=>'<tr><td>'+r.label+'</td>'+r.calibration.map(z=>'<td>'+fmt(z,4)+'</td>').join('')+'<td>'+(r.replaced?r.replaced.map(count).join(' / '):'—')+'</td></tr>').join('');
}
['view','stat','split'].forEach(k=>el(k).addEventListener('change',update));update();
</script></body></html>'''
