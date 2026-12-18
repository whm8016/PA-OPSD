"""Crosscheck two independent encodings. No claim that equal numeric readouts imply equal semantics."""
from common import *
from collections import Counter
from item_review import solve
EQUIV={
    '609':'将甲和乙合为一项，原题仍有三个人，先合并再求甲。',
    '613':'先把双手搬运率和趟数比例合成为单位产出。',
    '942':'两桶卖出同量后差不变，旧表设小桶余量。',
    '1033':'旧表设明年小林，重读设今年小林，相差一年。',
    '1082':'第三种分配剩下的座位需求须另算。',
    '1158':'旧表设短带剩长，重读设剪掉的长度。',
    '1241':'旧表设年龄差，重读设大象今年年龄，差15。',
    '1289':'前三天12与后续7改写成7x+15。',
    '1337':'旧式从现有两量反推总数，等价于先修正总数。',
    '1469':'旧式合并熊二和熊三，仍须拆回三个量。',
    '1958':'乙丙先合并为五份，原题有三量。',
    '1978':'旧表设乙转出后余量，重读设两筐原来相同的量。',
    '2291':'旧表直接使用了最大余数16，界限需由题意另验。',
    '3258':'50倍可由已知25倍直接加倍，不必先解出原数。',
    '4128':'50倍可由已知25倍直接加倍，不必先解出原数。',
    '419':'题目问盒数，选项是表达式，答案值相同未必代表选项辨析已覆盖。'
}
def run(out,folder='item_review01'):
    new=source(folder)/'training_only.jsonl'
    old=SRC/'algebra02/samples.jsonl'
    checkfile(old,read(source('lock01')/'inputs.json')[str(old.relative_to(ROOT))])
    sign(out,[old,new,source('blind01')/'hold.jsonl'])
    tab={v['q']:v for v in rows(old)}
    cases=[]
    for r in rows(new):
        q=r['q'];a=tab[q]
        assert r['answers']==solve(r)
        cases.append(dict(**r,group=r['kind']+('图' if r['image'] else '文'),legacy_coded=a['active'],
           legacy_values=a.get('values'),legacy_equation=a.get('equation'),legacy_skip=a.get('skip'),
           equal=(a['values']==r['answers'] if a['active'] and r['answers'] else None),
           audit_note=EQUIV.get(q,''),legacy_rel=a.get('operation'),legacy_goal=a.get('goal'),legacy_condition=a.get('condition')))
    lines(out/'training_only.jsonl',cases)
    def stats(xs):
        n=len(xs);covered=sum(r['legacy_coded'] for r in xs)
        readable=sum(r['answers'] is not None for r in xs)
        ok=sum(r['equal'] is True for r in xs);matched=sum(r['equal'] is not None for r in xs)
        return dict(n=n,clusters=len({x['cluster'] for x in xs}),coded=covered,readable=readable,matched=matched,correct=ok,
                    coverage=covered/n,conditional=ok/matched if matched else None,confirmed=ok/n)
    allstats={key:stats([x for x in cases if key=='all' or x['group']==key]) for key in ('all','填空文','单选文','填空图','单选图')}
    rng=np.random.default_rng(SEED)
    cnt=Counter(r['cluster'] for r in cases);hit=Counter(r['cluster'] for r in cases if r['legacy_coded'])
    W=rng.multinomial(len(cnt),np.full(len(cnt),1/len(cnt)),size=5000)
    coverage=(W@np.array([hit[i] for i in cnt]))/(W@np.array(list(cnt.values())))
    result=dict(groups=allstats,coverage_interval=np.quantile(coverage,[.025,.975]),mismatch=[x['q'] for x in cases if x['equal'] is False],
           no_legacy=[x['q'] for x in cases if not x['legacy_coded']],missing_image_text=[x['q'] for x in cases if x['answers'] is None],
           subject='selected train-frequency sample',reviewers='single independent re-reading, no human double coding',
           expansion='Do not extend full table; verify goal/condition and estimate restricted transfer only.')
    save(out/'verified.json',result);print(result)
