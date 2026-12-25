"""Bind proposed teaching snippets to actual, confirmed training examples only."""
import sys
from . import *


def cards(src, patches):
    assert len(patches)==len(set(int(k[0]) for k in patches))==17
    agreed={v['i']:v for v in src if v['procedure']=='AA'}
    assert set(agreed)=={i for i,num,example in patches}
    records=rows(DK/'demo01/payload/fit.jsonl')
    results=[]
    for i,num,example in patches:
        r=dict(agreed[i])
        m=[u for u in r['source'] if int(u['num'])==num]
        r['qid']=r['q']
        assert len(m)==1 and r['qid']!=str(num) and '？' in example
        tag=m[0]['outcome']
        if '没答对' in example:
            assert tag=='错误'
        elif any(word in example for word in ('做对','答对','算对','数对')):
            assert tag=='正确'
        else:
            assert i==46 and '做过' in example
        old=r['why'][0].split('｜')[0]
        a=records[i-1]
        assert old in a['content']==r['content'] and old not in example
        current=a['public'][1]['content'].split('\n学情记录')[0]
        assert current.startswith('当前题\n['+r['qid']+']')
        results.append(dict(i=i,current=current,image=r['image'],qid=r['qid'],previous=m[0],excerpt=old,
                            suggested_question=example,used_for_training=False,source_notes=r['why']))
    return results


def run(tag,cross):
    assert all(re.fullmatch('[a-z0-9_]+',k) for k in [tag,cross])
    d=ROOT/tag
    d.mkdir()
    p=ROOT/cross
    edits=ROOT/'建议片段02.json'
    dump(d/'start.json',dict(file=sha(edits),input=sha(p/'verified.json')))
    try:
        manifests,data,pairs=prepare()
        assert manifests==read(p/'source.json')['manifest']
        assert all(sha(p/k)==v for k,v in read(p/'verified.json')['files'].items())
        records=cards(rows(p/'joint.jsonl'),read(edits))
        lines(d/'review.jsonl',records)
        text=['# 把替学生编出的过程换成一个问题','',
              '两次 AI 阅读都认为下面 17 份训练示范断言了未记录的解题过程或具体错因。摘句只显示定位片段。第 62 行改用同一张卡的连线题，不再推断垃圾站点题的旧错因。原稿和证据见[逐项对照](review.jsonl)与[完整原文](../'+cross+'/joint.jsonl)。建议是新拟的教学片段，适合替换相关句群，不能直接与原稿后半段机械拼接。没有训练、评分或写回。图题要先核对原图。','',
              '|训练行|本题|可用旧题和结果|原文片段|可以怎样问|','|---:|---:|---|---|---|']
        for r in records:
            ref=r['previous']
            text.append(f"|{r['i']}|{r['qid']}|{ref['num']}，{ref['outcome']}|{r['excerpt']}|{r['suggested_question']}|")
        (d/'17个替代问法.md').write_text('\n'.join(text)+'\n','utf8')
        (d/'run.log').write_text('Verified a unique old item for each of 17 student cards. No training or scoring.','utf8')
        dump(d/'verified.json',dict(steps=0,api=0,gpu=0,n=len(records),code=sha(Path(__file__)),
                        files={u.name:sha(u) for u in d.iterdir()}))
        print(len(records))
    except Exception as exc:
        dump(d/'failed.json',dict(reason=repr(exc)))
        raise


if __name__=='__main__':run(*sys.argv[1:])
