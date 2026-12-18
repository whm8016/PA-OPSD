"""A compact audit appendix generated from exact, unrounded aggregate files."""
from common import *
from collections import defaultdict
def run(out):
    files=[];md=[];ext=[('stage','二阶段'),('dev','开发')]
    def R(a,b):
        p=source(a)/(b+'.json');files.append(p)
        checkfile(p,read(p.parent/'status.json')['files'][p.name]['sha256'])
        return read(p)
    def head(title):
        md.append('\n## '+title+'\n')
    def text0(s):md.append(s+'\n')
    def tab(title,items):
        md.append('| '+' | '.join(title)+' |')
        md.append('|'+'|'.join(['---']+['---:']*(len(title)-1))+'|')
        for x in items:
            assert len(x)==len(title),x
            md.append('| '+' | '.join(str(z) for z in x)+' |')
        md.append('')
    def f(x,n=5):
        if x is None:return '—'
        return f'{x:.{n}f}'.replace('-','−')
    def lim(z,k='both',n=5):
        if z is None or z[k] is None:return '—'
        return '['+', '.join(f(x,n) for x in z[k])+']'
    def delt(x,n=6):
        return '—' if not x else f(x['point'],n)+' '+lim(x,'both',n)
    text0('# LongTutor 第一路实测附表\n')
    text0('2026-12-18　[交互结果](../board02/LongTutor_第一路.html) · [全指标](../tables01/metrics.csv) · [配对区间](../tables01/comparisons.csv) · [校准分箱](../tables01/calibration.csv) · [干预分母](../tables01/replacements.csv) · [原始输入签名](inputs.json)')
    text0('P 是题难、题面和练习机会。T 加上本人总体和近期批次成绩。旧模型是已有初答 L 或再错 direct.local。A 指题目出现时的初答，B 指在当前已错时预测首个同末项新簇后题是否答错。损失按每人等权。AUC 只纳入有对有错的人。差值均为候选减对照，对数损失降低、AUC 升高表示改善。方括号未特别说明时为 5,000 次人和题簇交叉重采样的 95% 区间，预测固定。空白或横线表示无可比记录。')
    head('1　同一目标上的基线与校准')
    preds=[];effects=[];local=[];rates0=[];equal=[]
    for task in ('A','B'):
        for s,l in [('train','训练折外'),*ext]:
            name=task+'_'+s
            q=R('ms_score01',name);ci=R('ms_score01',name+'_ci');extra=R('rank_decomp01',name)['comparators']
            label=task+' '+l
            for k,k0 in [('opportunity','P'),('total','T'),('legacy','旧模型')]:
                a=q['calibration'][k]
                preds.append([label,k0,q['n'],q['people'],q['within']['people'],q['errors'],q['clusters'],f(q['loss'][k],6),f(q['within']['auc'][k]),f(q['brier'][k]),f(a['ece']),f(a['slope'],3)])
            for k,a,b in [('T−P',ci,'total-opportunity'),('旧模型−T',extra,'legacy-total')]:
                x=a['loss'][b];effects.append([label,k,f(x['point'],6),lim(x,'person'),lim(x,'cluster'),lim(x),delt(a['auc'][b],5)])
            if s=='train':continue
            for z,title in [('tag','原末项'),('path','完整路径'),('op','旧主操作'),('cond','旧条件'),('goal','旧所求分组')]:
                key=z+'-'+z+'_opp';x=ci['loss'][key]
                local.append([label,title,f(q['loss'][z+'_opp'],6),f(q['loss'][z],6),delt(x),f(x.get('holm'),3),delt(ci['auc'][key],5)])
                for kind,kind0 in [('other','他人'),('rotate','轮换')]:
                    tag=z+'_'+kind;v=q['rates'][tag]
                    rates0.append([label,title,kind0,q['n'],*[v[a]['n'] for a in ('supported','eligible','moved','raw','input','probability')],
                        f(v['probability']['share_all']*100,2)+'%',delt(ci['loss'][z+'-'+tag])])
            for k,txt in [('only_path-only_tag','路径−末项'),('only_content-only_path','学科路径−完整路径'),('only_op-only_path','主操作−路径'),('only_goal_one-only_cond_one','同所求−同条件')]:
                equal.append([label,txt,delt(ci['loss'][k]),delt(ci['auc'][k],5)])
    tab(['任务','模型','事件','学生','有对错','错误','题簇','损失','人内 AUC','Brier','ECE10','斜率'],preds)
    tab(['任务','差值','损失差','按人','按簇','双向','人内 AUC 差及双向区间'],effects)
    text0('B 的重采样题簇为终点题簇。旧实现和新实现含不同的平滑、列选择或正则，差异不能归因于某一个输入。旧参照胜过 T 的训练折外初答结果未在两个外部组稳定复现。')
    head('2　首轮路径和数学结构')
    text0('每层先增加该层题面和机会，再检验相同机会下是否值得加入该人的局部历史正误。主操作、条件、所求沿用回顾性旧资源，六条部分编码排除。Holm 栏是按任务和学生组分别对路径、操作、所求三项双向重采样尾部比例做的校正，仅供参考。')
    tab(['任务','层','对照损失','候选损失','损失差及区间','Holm','AUC 差及区间'],local)
    text0('下表在共同静态和机会列上每次只读一个同维局部表现块。')
    tab(['任务','替换关系','损失差及区间','人内 AUC 差及区间'],equal)
    head('3　真实与替换输入比较')
    text0('本表只交换该层新增的局部表现。可换为有等能力匹配供者或曾出现可轮换的混合批。实际移动为换人，或涉及的历史正误已经移动。原值、输入、预测分别指汇总后、标准化剪裁和删重复列后、模型读出后确实变化。改率是预测变化除全部事件。损失为真实减替换。完整分母及各步人数见 [CSV](../tables01/replacements.csv)。')
    tab(['任务','层','替换','全部','支持','可换','移动','原值','输入','预测','改率','损失差及区间'],rates0)
    head('4　实际下一题和同类后题')
    nx=R('next_fit01','summary');t=[]
    for s,l in ext:
        for k,lab in [('all','全部'),('initial','仅初答'),('repeated','仅重做')]:
            v=nx[s+'_'+k];a=v['ci']['loss']
            t.append([l,lab,v['n'],v['people'],v['within']['people'],f(v['loss']['opportunity']),f(v['loss']['total']),delt(a['total-opportunity'],5),delt(a['retry-total'],5)])
    tab(['组别','下一题','事件','学生','有对错','P','T','T−P','重做增强−T'],t)
    text0('以下从同一批起点出发。换配发生在标签构造阶段，任何预测都看不到后题。未见后题不计入对数损失。同一后题多次命中仅保留最早起点。保留和新增的计数在去重之前。')
    t=[];r=[]
    for s,l in ext:
        for root,items in [('relink01',[('full','完整路径'),('subject','学科路径')]),('math_links01',[('fixed','原末项'),('operation','同操作'),('same_role','同所求'),('same_condition_role','同条件所求'),('transfer','异情境'),('strict_transfer','严格异情境')])]:
            for k,lab in items:
                v=R(root,'summary')[k][s]
                t.append([l,lab,v['anchors'],*[v.get(z,0) for z in ('same','switch','gained','lost','both_absent','ties','collision_removed','counted','intact_after')]])
                path=root=='relink01'
                a=R('relfit01' if path else 'repeat_score01',f'{k}_{s}_all')
                key='path-path_opp' if path else 'joint-exposure'
                ci=a['paired' if path else 'ci']['loss'][key]
                q=R('relfit01' if path else 'repeat_score01',f'{k}_{s}_'+('intact' if path else 'untied'))
                r.append([l,lab,a['n'],a['people'],a['within']['people'],f(a['loss']['total']),delt(ci,5),
                    ('原端点' if path else '无并列')+f" {q['n']}",delt(q['paired' if path else 'ci']['loss'][key],5)])
    tab(['组别','规则','起点','相同','改配','新增','失去','均无','有并列','去重数','计分','终点仍相同'],t)
    text0('路径两行比较完整路径表现减路径机会，其余行比较全部新数学表现减数学机会。每个差值只在同一队列内计算。无并列切片沿用全队列权重。人内没有正反题对的组无法计算 AUC。')
    tab(['组别','规则','计分','学生','有对错','T','局部损失差及区间','敏感性切片','切片损失差及区间'],r)

    head('5　新数学结构、迁移与额外证据')
    t=[];nt=[];ra=[]
    for s,l in ext:
        for g,k,txt in [('all','operation','全量 · 主操作'),('all','same_role','全量 · 同所求'),('all','same_condition_role','全量 · 同条件所求'),('all','joint','全量 · 合用'),
             ('new_coded','joint','新簇已编码'),('operation','operation','新簇有同操作'),('same_role','same_role','新簇有同所求'),
             ('same_condition_role','same_condition_role','新簇有同条件所求'),('transfer','transfer','异情境同所求'),('strict_transfer','strict_transfer','再同条件')]:
            v=R('structure_score02',f'{s}_{g}')
            t.append([l,txt,v['n'],v['people'],v['clusters'],v['within']['people'],f(v['loss']['exposure']),delt(v['ci']['loss'][k+'-exposure']),delt(v['ci']['auc'][k+'-exposure'],4) if v['ci']['auc'] else '—'])
        for k,txt in [('operation','同操作'),('same_role','同所求'),('same_condition_role','同条件所求'),('transfer','换情境'),('strict_transfer','换情境也同条件')]:
            g=R('novelty01','summary')[k][s+'_first_cluster']['full']
            x=R('novel_score01',s+'_'+k+'_new_evidence')
            nt.append([l,txt,g['n'],g['any_new'],g['only_new'],g['edges_new'],x['people'],x['within']['people'],delt(x['ci']['loss'][k+'-exposure'])])
        for name,r,v in [('A','初答',R('structure_score02',s+'_all')),('B','再错',R('repeat_score01','fixed_'+s+'_all'))]:
            for k,txt in [('operation','同操作'),('same_condition_role','同条件所求'),('joint','合用')]:
                for action,tt in [('other','换人'),('rotate','轮换')]:
                    key=k+'_'+action
                    w=v['rates'][key]
                    ra.append([l,r,txt,tt,v['n'],w['supported']['n'],w['eligible']['n'],w['input']['n'],w['probability']['n'],
                               f(w['probability']['share_all']*100,2)+'%',delt(v['ci']['loss'][k+'-'+key])])
    text0('以相同题面、完整路径和所有新数学机会为控制，局部表现逐项添加。每行固定预测和观察分母。换情境要求不同题簇、主操作相同、单一所求角色相同、场景组不同且明确。')
    tab(['组别','条件','事件','学生','簇','有对错','机会控制','损失差及区间','AUC 差及区间'],t)
    text0('只看学生首次接触题簇时的历史。新增目标指存在至少一条完整路径匹配不到的数学证据，仅新增指所有该类数学证据都不共享完整路径。最后三列的分母为新增目标。历史条数按目标与证据对计。这里没有重新拟合。')
    tab(['组别','匹配依据','有支持','新增目标','仅新增','新增证据对','学生','有对错','损失差及区间'],nt)
    text0('同一固定队列上的新数学负控。支持要求起点严格在先已有相应历史。分母与前后两题都已编码的人数不同。')
    tab(['组别','任务','层','替换','事件','支持','可换','输入改变','预测改变','改率','真实减替换'],ra)
    head('6　同一历史批里的差异与直接排序')
    p=[];r=[];s1=[]
    for s,l in ext:
        a=R('contrast_score01',s+'_all')
        for k,h in [('semantic','题干相似度'),('path','完整路径'),('operation','同操作'),('direction','条件和所求')]:
            x=a['coverage']
            p.append([l,h,a['n'],x[k+'_ct']['n'],x[k+'_mixed']['n'],x[k+'_differs']['n'],x[k+'_differs']['people'],
               delt(a['ci']['loss'][k+'-'+k+'_opp']),delt(a['ci']['loss'][k+'-'+k+'_rotate'])])
        for scope,desc in [('all','同批'),('close','同批相近题难')]:
            q=R('rank_score02',s+'_'+scope)
            for name,height in [('rank-BCE_total','直接排序对 T'),('path-rank','加完整路径'),('same_condition_role-rank','加同条件所求'),('joint-rank','数学表现合用')]:
                r.append([l,desc,height,q['people'],q['pairs'],delt(q['auc']['ci'][name],5),delt(q['pairloss']['ci'][name],5)])
        for task in ['A','B']:
            z=R('rank_decomp01',task+'_'+s)
            s1.append([task+' '+l,z['n'],z['pairs']['same']['n'],*[delt(z['estimate'][k]) for k in ('overall','same','across','shared_shift','item_specific')]])
    text0('同一学生在过去同批里的两侧题目都可比较，才构成一个有支持的历史批次。原始正误差与模型所用的难度校正差分开统计。')
    tab(['组别','比较','初答','有支持','至少一批正反','成绩有差异','涉及学生','真实减机会','真实减轮换'],p)
    text0('直接排序只用同批的一错一对训练，不输出校准概率。相近题难指两道题的历史同伴平滑正确率相差至多 0.05。')
    tab(['组别','题对','比较','学生','对数','同批 AUC 差及区间','成对损失差及区间'],r)
    text0('T 减 P 的人内 AUC 拆解。按人的总题对数作分母。同批加跨批等于总变化。公共平移加题间差也等于总变化，后两项平均两种加入顺序。')
    tab(['任务','全部题对','同批题对','总变化','同批贡献','跨批贡献','公共平移','题间差'],s1)
    head('7　行为序列、语义和融合')
    nn=[];cc=[]
    for s,l in ext:
        q=R('seqscore01',s)
        ci=R('seqscore01',s+'_ci');m=q['ensemble']
        for k,name in [('plain','不读细粒度历史'),('gru','批次 GRU'),('akt','批次 AKT'),('semantic','AKT 加题干'),('math','AKT 加旧数学'),('fusion','两者都加')]:
            nn.append([l,name,*[f(q['seeds'][str(seed)]['loss'][k]) for seed in (42,314,2026)],
                   f(m['loss'][k]),f(m['within']['auc'][k]),f(m['calibration'][k]['ece']),f(m['calibration'][k]['slope'],3)])
        for left,right in R('seqscore01','settings')['main']+[['semantic','legacy'],['fusion','total'],['fusion','fusion_rotate']]:
            t0=left+'-'+right
            cc.append([l,left,right,delt(ci['loss'][t0]),f(ci['loss'][t0].get('holm'),4),delt(ci['auc'][t0],5)])
    tab(['组别','分支','种子 42','314','2026','平均概率损失','人内 AUC','ECE','斜率'],nn)
    text0('先等权平均三个种子的预测概率，再计分。训练折外、单种子、真实和替换读出见 [metrics.csv](../tables01/metrics.csv)。相同权重的神经负控交换整个历史上下文，解释范围比线性局部列替换更宽。')
    tab(['组别','候选','对照','损失差及区间','同族 Holm','人内 AUC 差及区间'],cc)
    sign(out,sorted(set(files)))
    (out/'实测附表.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    print(len(set(files)),'verified summaries',sum(s.startswith('| ') for s in md),'rows including headers')
