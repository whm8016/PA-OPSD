"""Inspect every hit-to-no-ID change. Never assign a score or infer a citation from a topic."""
from .pack import *
from ...tutor_repair.task import split,q,H,date
import re
from datetime import datetime
def run(out,mech,clock):
    out.mkdir()
    src=read(BASE/mech/'free.jsonl')
    meta=read(BASE/clock/'checked.jsonl')
    snippets=[];stats={}
    for arm in ('equal','math'):
        examples=[]
        for j,(x,v,raw) in enumerate(zip(read(BASE/'panel01/dev.jsonl'),src,meta,strict=True)):
            assert x['id']==v['id']==raw['id']
            a=v['parent'];b=v[arm]
            if not (a['hit'] and b['silent']):continue
            cur,card,_=split(x)
            old=[h for h in card[H] if q(h)==a['first']]
            assert old and all(h.endswith('结果: 正确') for h in old)
            before=b['text'][:45]
            cue=re.search('刚才|之前|以前|上次|还记得',before)
            # Descriptive only. Require an exact contiguous pair of Han characters.
            def words(s):return set(re.findall(r'(?=([一-鿿]{2}))',s))
            body=lambda h:h.partition('知识点:')[0].split('\n',1)[-1]
            tokens=words(before)-words(body(cur))-words('小同学表现得非常棒题目这道那道')
            overlap=tokens&words(body(old[0]))
            distinct=overlap-set().union(*(words(body(h)) for h in card[H] if q(h)!=a['first']))
            item=dict(j=j+1,id=x['id'],q=x['q'],parent=a['first'],cue=cue[0] if cue else None,exact=sorted(distinct),
                 full_seconds=raw['parent']['full'],opening=before,all=card[H],answer=b['text'],old=a['text'])
            examples.append(item)
        write(out/(arm+'.jsonl'),examples)
        stats[arm]=dict(n=len(examples),cue=sum(bool(t['cue']) for t in examples),just=sum(t['cue']=='刚才' for t in examples),
             unique=sum(bool(t['exact']) for t in examples),both=sum(bool(t['exact'] and t['cue']) for t in examples))
        snippets += ['## '+('数学加权' if arm=='math' else '等权')+'，共 '+str(len(examples))+' 人','']
        for t in examples:
            snippets+=[f"### 开发第 {t['j']} 人，当前题 {t['q']}，原稿首引 {t['parent']}",'',
                '新稿前 45 字含时间词或回忆词　'+(t['cue'] or '未检出')+'。只与原首引题干重合的双字片段　'+('、'.join(t['exact']) or '无')+'。','']
            for name,s in [('原卡旧题','\n\n'.join(t['all'])),('原稿',t['old']),('新稿',t['answer'])]:
                snippets += ['**'+name+'**','','~~~text',s,'~~~','']
    report=['# 原稿首引答对，新稿没有异题编号的所有情况','',
        '这些样本有可能改用题目描述。为方便逐人查阅，列出新稿前 45 字与旧题干相同、未在当前题干和卡上其他编号题干中出现的连续双字，去掉少数问候语片段。短语可能偶然相同，尤其是通用词。此处不据此补算命中或调整官方分。','']
    (out/'编号变化原文.md').write_text('\n'.join(report+snippets),'utf8')
    save(out/'done.json',dict(stats=stats,source=sha(BASE/mech/'free.jsonl'),api=0,entry=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(stats)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],*sys.argv[2:])
