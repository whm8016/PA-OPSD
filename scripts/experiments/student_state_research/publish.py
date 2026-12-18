"""Export only the strictly observable facts and question-only structure. No sibling run needed at use time."""
from common import *
from lookup import build_state,VERSION,ITEM_VERSION,TASK,CHANNELS
from collections import defaultdict,Counter
NOTES="""# LongTutor 第一路只读交付

请只复制本目录。部署仅需 Python 标准库和同一目录内的文件。不要从目录外读训练核验稿或任何未来标签。数据只用于项目内受控使用。

- 每条状态按 sample_id、current_question_id、cutoff、task、version 五个字段精确匹配。时间是原记录中的本地时间，保留已有的小数秒。任务 current_error 仅表示当前问题已错。没有再错预测和个人错因。
- 每项 support_i 指历史答对，counter_i 指历史答错。这里的支持对象是历史正确率。两列不是掌握或失误诊断。i 从 0 开始，pos 是原始样本内从 1 开始的位置。相同时刻整批排除。题号和索引仅供 Harness 回查。
- overall、recent3 只用当前时刻以前的首次作答。same_question、same_cluster 保留全部尝试。路径和数学匹配只计其他题簇的初答。opposing_retries 保留前后不一致的事实。每批对同一通道贡献一个等权平均。删去任一批后的范围表示历史统计敏感性，并非置信区间。
- 完整路径、题簇和研究者按题面标注的操作需要随包附带。路径来自静态题库。单人判读有误差，未覆盖表示未知。题面数字位置是原始静态 stem 的字符偏移，右端不含。skills.json 定义按列顺序编码的解法内 Q。1 仅在该解法需要，0 在该解法不用，? 未知。列出的可行解法未穷举。不把步骤当作学生掌握真值。
- 试验时可分只看总体与启用题面资源两种条件。先用历史总体和原始可查事实。操作关系只是一条匹配依据。避免将完整表、真实题号、研究代码、参考解、他人信息送进模型。

在本目录运行 Python 可读取第一行的键并查询。

    import json, lookup
    with open("index.jsonl", encoding="utf8") as source:
        first = json.loads(next(source))
    args = [first[k] for k in ("sample_id","current_question_id","cutoff")]
    state = lookup.get_state(*args)
    item = lookup.get_item(args[1])
    view = lookup.facts(*args)  # 只给出历史总体和最近三个批次的描述统计
    fact = state["channels"]["overall"]
    if fact["counter_i"]:
        event = lookup.resolve(*args, fact["counter_i"][-1], "overall")

get_state、get_item 和 resolve 返回给 Harness，含真实索引。向模型提供数值时可使用 facts，默认只选 overall 和 recent3，返回中不含题号、样本标识、事件索引和绝对时间。其他关系用于研究对照，需在 channels 参数里明确列出。历史率不等于个人错因或再错概率。

Store(目录).replay 只接受已冻结的样本、题目和截止时刻，以及完整的本人历史。逐条应有 sample_id、i、pos、t、q、correct，最后一项为 0 或 1。排除同刻和未来后，重建的前缀须逐条与存档匹配。缺行、改动、无效时刻、无权引用或错版将抛出 StateError。请在调用层记录错误并退回无状态。低层 build_state 是无索引的计算辅助函数，无法验证外部数据是否完整，不可代替正式查询。
"""
def run(out,cat='catalogue02',lock='lock01'):
    l=source(lock);c=source(cat)
    sign(out,[l/f for f in ('people.jsonl','events.jsonl','outcomes_A.jsonl')]+[c/'items.jsonl',c/'skills.json',HERE/'lookup.py'])
    release=out/'release';release.mkdir()
    for p in (c/'items.jsonl',c/'skills.json',HERE/'lookup.py'):shutil.copyfile(p,release/p.name)
    (release/'README.md').write_text(NOTES,encoding='utf8')
    people=list(rows(l/'people.jsonl'))
    items={r['question_id']:r for r in rows(c/'items.jsonl')}
    history=defaultdict(list)
    for a,y in zip(rows(l/'events.jsonl'),rows(l/'outcomes_A.jsonl'),strict=True):
        assert a['i']==y['i'] and a['t']==y['reveal']
        person=people[a['u']-1]
        history[a['u']].append(dict(sample_id=person['sample_id'],i=a['i'],q=a['q'],t=a['t'],pos=a['pos'],correct=1-y['miss']))
    index=[];info=[];counts=defaultdict(Counter)
    with (release/'states.jsonl').open('wb') as f:
        for person in people:
            u=person['u'];sid=person['sample_id'];q=person['q'];cut=person['t'];sp=person['split']
            assert len(history[u])==199
            z=build_state(sid,q,cut,history[u],items)
            data=dumps(z)
            for x in [sp,'all']:
                g=counts[x];g['rows']+=1;g['prior']+=len(z['evidence']);g['conflicting']+=bool(z['opposing_retries'])
                g['coded_query']+=bool(items[q]['math'])
                g['tied_excluded']+=199-len(z['evidence'])
                g['with_tie']+=len(z['evidence'])<199
                for h in CHANNELS:
                    a=z['channels'][h];g[h]+=bool(a['n_events'])
                    g[h+'_mixed']+=int(bool(a['counter_i'] and a['support_i']))
            index.append(dict(sample_id=sid,current_question_id=q,cutoff=cut,task=TASK,version=VERSION,offset=f.tell(),length=len(data),
                 digest=hashlib.sha256(data).hexdigest()))
            info.append(dict(u=u,id=sid,q=q,cutoff=cut,split=sp,prior=len(z['evidence']),bytes=len(data)))
            f.write(data)
    assert len(index)==len({x['sample_id'] for x in index})==700 and counts['all']['tied_excluded']==816
    lines(release/'index.jsonl',index);lines(out/'samples.jsonl',info)
    save(out/'summary.json',counts)
    files={q.name:sha(q) for q in sorted(release.iterdir()) if q.is_file()}
    save(release/'manifest.json',dict(version=VERSION,item_version=ITEM_VERSION,items=len(items),states=len(index),task=TASK,
         time='original timestamp including fractional seconds, exclusive',sources={'static_catalog_sha256':sha(c/'items.jsonl'),'prefix_manifest_sha256':sha(l/'events.jsonl')},sha256=files))
    save(out/'seal.json',dict(manifest=sha(release/'manifest.json'),files=files))
    print('release rows and evidence',len(index),counts['all']['prior'],'coded',counts['all']['coded_query'])
