"""Re-reading the natural replies. No use of judge scores or forced-prefix evidence."""
import csv
from collections import Counter
from pathlib import Path
import sys
from .train import read, sha, dump


def get(root,name):
    meta=read(root/name/'verified.json')
    p=root/name/'records.json'
    assert sha(p)==meta['records']
    records=read(p)
    lookup={(x['arm'],x['i']):x for x in records}
    assert len(records)==len(lookup)==meta['n']
    return lookup,meta['records']


def main(out,one,two):
    a,h1=get(out.parent,one)
    b,h2=get(out.parent,two)
    assert a.keys()==b.keys() and h1!=h2
    arms=''.join(g for g in 'SABCDE' if (g,1) in a)
    assert len(a)==len(arms)*140
    stats={}
    details=[]
    for g in arms:
        counts=Counter()
        table=Counter()
        first=[];second=[];joint=[];both_pos=[]
        for i in range(1,141):
            x,y=a[g,i],b[g,i]
            assert x['source']!=y['source']
            assert all(x[k]==y[k] for k in ('id','text','history','raw'))
            l,r=x['decision'],y['decision']
            table[l+r]+=1
            counts['same_code']+=int(l==r)
            counts['same_flag']+=int((l=='W')==(r=='W'))
            same = x['position']==y['position']
            counts['same_case']+=int(l==r and same)
            if l=='W':first.append(i)
            if r=='W':second.append(i)
            if l==r=='W':
                joint.append(i)
                if same:
                    assert x['evidence']==y['evidence'] and x['evidence'].endswith('错误')
                    both_pos.append(i)
            if l!=r or not same:
                details.append([g,i,l,r,x['position'],y['position'],x['quote'],y['quote'],
                    x['text'],'\n\n'.join(x['history'])])
        assert sum(table.values())==140
        union=sorted(set(first)|set(second))
        stats[g]=dict(**counts,matrix=dict(table),first=first,second=second,intersection=joint,
                      union=union,same_record=both_pos)
    fp=out/'两次审阅差异.csv'
    with fp.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['组','开发行','第一判定','第二判定','第一记录','第二记录','第一引文','第二引文','首答','可引用旧题'])
        w.writerows(details)
    text=['# 将首答重新打乱后再查一次','',
          '第二轮重新随机排列，独立逐人阅读可见旧题和首答。每次都隐藏组名与分数，每个分片按相同规则选一条优先级最高的正误陈述。程序再核对原文、引用位置和正误。两次都保留全部分母，原表继续使用第一轮。','',
          '|组别|六类标签一致|错说成对判定一致|第一轮错说成对|第二轮错说成对|两轮都标|同时指向同一条旧题|至少一轮标|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,r in stats.items():
        text.append('|'+'|'.join(map(str,[g,str(r['same_code'])+'/140',str(r['same_flag'])+'/140',
                    *(len(r[k]) for k in ('first','second','intersection','same_record','union'))]))+'|')
    text+=['','两轮都标且定位一致是较保守的核查口径，至少一轮标用于查看敏感性。两者不能当作真实错误率的统计置信区间。模型审阅可能共享偏差，不能替代人工核实。','',
           f'[逐一核对分歧](两次审阅差异.csv) · [第一轮](../{one}/正误证据.csv) · [第二轮](../{two}/正误证据.csv)']
    (out/'README.md').write_text('\n'.join(text)+'\n','utf8')
    dump(out/'verified.json',dict(arms=arms,n=len(a),inputs={one:h1,two:h2},groups=stats,
         differences=sha(fp),summary=sha(out/'README.md'),code=sha(Path(__file__)),api=0))
    print('\n'.join(text[5:6+len(arms)]))


if __name__=='__main__':
    main(Path(sys.argv[1]),*sys.argv[2:])
