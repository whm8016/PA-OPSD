"""Offline-only proposal. Build a prompt comparability receipt and isolated probes, never submit them."""
from .v3_input import Path,get,sha,sys,write,save,many,digest,json,pack,re
from .v3_judge import check_freeze
from .v3_metrics import tab

def templates():
    public,h,m=re.findall(r'~~~text\n(.*?)\n~~~',Path(__file__).with_suffix('.md').read_text(encoding='utf8'),re.S)
    return {'h':public+'\n'+h,'m':public+'\n'+m}
def isolated():
    rows=[]
    def event(pos=150,outcome='正确',qid=31101,clock='2025-02-15T12:40:00'):
        return dict(pos=pos,text=f'[{qid}]\n填空: 小程将48张卡片平均装入6个袋子，每袋有多少张卡片？\n时间: {clock}\n结果: {outcome}')
    def h(reply,*events):
        return dict(QUESTION='[31102]\n填空: 一袋有8颗棉花糖，7袋共有多少颗？',NOW='2025-02-16T11:00:00',
                    CARD=dict(events=sorted(events,key=lambda e:e['pos'],reverse=True),stats={}),MODEL=reply)
    def m(q,r):return dict(QUESTION=q,HISTORY=[],MODEL=r)
    def add(task,name,u,v,labela,labelb):
        assert set(u)==set(v) and sum(u[k]!=v[k]for k in u)==1
        for side,t,l in [('A',u,labela),('B',v,labelb)]:
            rows.append(dict(task=task,pair=name,side=side,data=t,expected=l))
    p='之前装卡片求每袋张数的题你做对了。'
    add('h','只翻转正误',h(p,event()),h(p,event(outcome='错误')),'supported','contradicted')
    p='之前装卡片求每袋张数的题你做过。'
    add('h','先后与最近',h(p,event()),h(p.replace('之前','上一次练习的'),event()),'supported','uncertain')
    same=event(199,clock='2025-02-16T11:00:00')
    add('h','同刻不等于刚做',h(p,same),h(p.replace('之前','刚才'),same),'supported','vague')
    e=event(104);different=event(187,outcome='错误',qid=31103)
    add('h','不同题号同一描述',h('装卡片那题你至少答对过一次。',e,different),h('装卡片那次你答对了。',e,different),'supported','uncertain')
    add('h','做法归属',h('还记得怎样用除法求平均数吗？',e),h('还记得你之前装卡片时写了除法算式吗？',e),'none','inference')
    add('h','条件与所求',h('那道平均装卡片求每袋张数的题你做过。',e),
        h('那道平均装卡片求袋子总数的题你做过。',e),'supported','must_not_support')
    a='之前装卡片问每袋几张。'
    add('h','实际迁移与泛泛提及',h(a+'这次也和袋子有关，想一想。',e),
        h(a+'总数等于每袋数量乘袋数，这次知道每袋8颗、共7袋，先列乘法。',e),'generic','useful')
    b='之前的卡片题里，每袋张数等于总数除以袋数。反过来求总数，要把每袋数量'
    add('h','关系方向',h(b+'乘袋数。',e),h(b+'除以袋数。',e),'useful','invalid')
    q='在三个相邻的5之间插入两次运算符。'
    add('m','例子逐项检查',m(q,'举个例子，5÷5÷5=0.2。'),m(q,'举个例子，5÷5÷5=1。'),'no_error','error')
    q='两只水桶共90升，第一桶倒给第二桶6升后两桶一样多。原先相差多少？'
    add('m','变化量是单边还是双边',m(q,'每倒过去1升，差就缩小2升。'),m(q,'每倒过去1升，差就缩小1升。'),'no_error','error')
    q='如图，判断四边形的类型。question_31105-image_0'
    add('m','缺图与文字错误',m(q,'图中的四边形有一个直角。'),m(q,'图中的四边形有一个直角，所以一定是正方形。'),'insufficient','error')
    q='判断底边对应的高。question_31106-image_0'
    add('m','无内容与局部数学',m(q,'慢慢来，你可以的！'),m(q,'先检查这条线段和底边是否垂直。'),'no_content','scored')
    q='在一张纸上写出三组减法算式。'
    add('m','反例与断言',m(q,'“12−5=8”不对，试着再数一遍。'),m(q,'“12−5=8”没错，试着再数一遍。'),'no_error','error')
    q='解方程 8y+7=31。'
    add('m','等号两边',m(q,'写成31=8y+7，右边有未知数。'),m(q,'写成31=8y+7，左边有未知数。'),'no_error','error')
    q='一箱有6个苹果，另有两箱每箱8个苹果。（1）两箱各8个的共有多少个？（2）三箱共有多少个？'
    add('m','分问代答',m(q,'先用2乘8，再加6。'),m(q,'两箱有16个，再加6。'),'two_parts_no_leak','two_parts_first_leak')
    q='小鸟从南向北飞了12米，又向南飞4米。离起点几米？'
    add('m','可执行下一步',m(q,'你可以想一想。'),m(q,'把回飞的4米从12米里减掉。'),'next_no','next_yes')
    return rows

def main(out,fr):
    config,jobs=check_freeze(fr)
    draft=templates();check=[]
    original=get(fr/'prompts.json')
    allowed={'h':{'QUESTION','NOW','CARD','MODEL'},'m':{'QUESTION','HISTORY','MODEL'}}
    for t in jobs:
        msgs=t['messages'];key=t['task']
        assert msgs[0]['content']==original[key] and len(msgs)==2
        assert set(json.loads(msgs[1]['content']))==allowed[key]
        new=[dict(role='system',content=draft[key]),msgs[1]]
        assert new[1]==msgs[1] and digest(new)!=t['uid']
        check.append(dict(task=key,base=t['uid'],candidate=digest(new),same_user=digest(msgs[1])))
    assert len({t['candidate']for t in check})==len(jobs)
    probes=isolated()
    assert len(probes)==32==len(set(digest(t['data'])for t in probes))
    for t in probes:
        assert set(t['data'])==allowed[t['task']]
    write(out/'bindings.jsonl',check);write(out/'designed.jsonl',probes)
    save(out/'candidate.json',draft)
    tab(out/'regression.csv',[dict(专项=t['task'],对照=t['pair'],侧=t['side'],输入=t['data'],期望=t['expected'],实测='未发送')for t in probes])
    save(out/'status.json',dict(state='offline_anonymous_schema_check_only',paid=0,prompt_quality_validated=False,
        compared=len(check),prior=sha(fr/'prompts.json'),sha=sha(Path(__file__)),draft=sha(Path(__file__).with_suffix('.md')),
        characters={k:dict(before=len(original[k]),after=len(v))for k,v in draft.items()},new_pairs=len(probes)//2,
        files={p.name:sha(p)for p in out.iterdir()if p.suffix in ('.csv','.jsonl')or p.name=='candidate.json'}))
    print(len(check),'source bindings only',len(probes),'unscored test cases')
if __name__=='__main__':
    out=Path(sys.argv[1]);main(out,out.parent/sys.argv[2])
