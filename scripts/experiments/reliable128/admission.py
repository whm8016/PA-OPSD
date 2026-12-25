"""Check exact correspondence to the archived review. No general certification of new text."""
from . import R,FIT,PANEL,sha,rows,read,digest,section
from pathlib import Path
import sys

def demand(value,name):
    if not value:raise ValueError('需重新核验。'+name)

def certify(items,checked,summary,details,index):
    demand(len(items)==len(checked)==len(details)==len(index)==128,'人数或材料缺失')
    demand([x['id'] for x in items]==index==[x['id'] for x in checked],'样本或顺序改变')
    demand(summary['gate']['status']=='reviewed_static_material_only','缺完整材料结论')
    demand(summary['gate']['pending_flagged_risks']==0,'尚有待查风险')
    for j,(t,src,ref) in enumerate(zip(items,checked,details,strict=True),1):
        demand(ref['i']==j,f'第{j}人序号不符')
        demand(set(t)==set(src)=={'id','public','prediction','teacher','content'},f'第{j}人字段改变')
        demand(t['public']==src['public'] and t['prediction']==src['prediction'],f'第{j}人公开输入改变')
        demand(digest(t['content'])==ref['final_ce'],f'第{j}人示范改动')
        # Never let an altered delimiter, hidden side channel, or a second teacher turn pass.
        demand(t['teacher']==[t['public'][0],dict(t['public'][1],content=t['public'][1]['content']+'\n教师备课（不照抄）\n'+ref['text'])],
                  f'第{j}人教师输入改动')
        demand(digest(section(t))==ref['final_teacher'],f'第{j}人备课改动')
    demand(digest(items)==summary['new_inputs_sha'],'整份内容与复核清单不符')
    return True

def verify_file(path):
    d=R/'final01'
    m=read(d/'manifest.json')['output']
    for f in ('cases.jsonl','summary.json','amend.jsonl','delivery.jsonl','fit.jsonl'):
        demand(sha(d/f)==m[f],f+' 已改变')
    summary=read(d/'summary.json')
    demand(sha(FIT)==summary['previous']['fit'],'旧对照变动')
    a=rows(d/'amend.jsonl')
    c=rows(d/'cases.jsonl')
    delivery=rows(d/'delivery.jsonl')
    changed=[x['i'] for x in delivery if x['modified']]
    demand(len(c)==len(delivery)==128 and changed==summary['release']['additional'] and len(changed)==18,'补查后版本不符')
    demand([x['i'] for x in delivery if x['weak_label']]==[37,74],'选项证据修订缺失')
    for tag in ('blind3','blind5'):
        demand([x['i'] for x in delivery if x['ballot']==tag]==[w['i'] for w in rows(R/tag/'changes.jsonl')],'补查范围不符')
        demand(sha(R/tag/'changes.jsonl')==read(R/tag/'manifest.json')['changes'],'补查证据被修改')
    for v,x in zip(c,delivery,strict=True):
        demand(v['i']==x['i'] and ('release'in v)==x['modified'],'逐人证据与交付不符')
        text=v['release'] if x['modified']else dict(R=v['body']['R3'],T=v['body']['T3'])
        demand(x['R']==text['R']and x['T']==text['T'],'交付文本不符')
    ref=[dict(v,text=x['T'])for v,x in zip(a,delivery,strict=True)]
    certify(rows(path),rows(FIT),summary,ref,read(PANEL)['fit'])
    demand(sha(path)==m['fit.jsonl'],'文件字节有差异')
    return dict(n=128,sha=sha(path),contents='已核对的材料',new_training=False)

if __name__=='__main__':
    print(verify_file(Path(sys.argv[1]) if len(sys.argv)>1 else R/'final01/fit.jsonl'))
