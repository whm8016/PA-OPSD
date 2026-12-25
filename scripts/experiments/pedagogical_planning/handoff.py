"""Export train-only examples. No individual dev rows or scoring data are copied to delivery/."""
from .common import *
from .panels import sample,encoder,encode,panel_arm
from .binding import request_id
from .math_cards import check,tail,neutral
from .state_release import package
from .events import key,verify_event
from .release_binding import Binder
import math
def run(out,teacher,release):
    meta=load(pin(teacher,root=NEW))
    assert meta['split']=='train' and meta['training_samples']==6 and meta['complete_same_prefix']
    audit=load(pin(meta['phase'],root=NEW));assert audit['split']=='train' and audit['mode']=='math'
    gpu=NEW/audit['gpu'];cfg=load(gpu/'result/config.json')
    check_gpu=load(pin(audit['gpu'],root=NEW))
    assert sha(gpu/'result/config.json')==check_gpu['hashes']['result/config.json']
    assert cfg['loaded']==392 and cfg['training']==False and cfg['adapter']==sha(ORIGINAL/'adapter/adapter_model.safetensors')
    pub=rows(pin(teacher,'train_public.jsonl',NEW));pri=rows(pin(teacher,'train_privileged.jsonl',NEW))
    g=sample('train',audit['gate'])
    assert len(pub)==len(pri)==len(g)==6
    assert not ({t['cluster'] for t in g}&{t['cluster'] for t in sample('dev',audit['gate'])})
    folder=out/'delivery';folder.mkdir()
    inputs=[];frozen_plan=[];checks=[];labels=[]
    for x,y,t in zip(pub,pri,g,strict=True):
        pid=x['key']
        assert pid==y['key'] and t['split']==x['split']==y['split']=='train' and 1<=x['u']==t['u']<=420
        assert t['q']==x['q'] and x['cutoff']==t['t']
        a=panel_arm(t,'own')
        assert x['prompt_ids']==a['ids']==public_ids(encoder(),x['messages']) and x['messages']==a['messages']
        assert x['receipt']==request_id(t,'own')
        assert all(verify_event(t,c['event']) for c in t['candidates'])
        assert x['choice']==encoder().decode(x['trajectory']) and len(x['trajectory'])==5
        assert all(tok in opts for tok,opts in zip(x['trajectory'],a['options'],strict=True))
        prefix=x['prompt_ids']+x['trajectory']
        ref=check(t['q']);clue=ref['clue'];name=ref['role']
        assert x['plain_tail']==encode(tail(name,None))
        assert y['correct']==ref['relation'] and y['incorrect']==ref['counterexample'] and y['clue']==clue
        assert y['correct_ids']==encode(y['correct'])+[151645] and y['wrong_ids']==encode(y['incorrect'])+[151645]
        assert all(clue not in v['content'] and t['sample_id'] not in v['content'] for v in x['messages'])
        inputs.append(dict(id=pid,split='train',messages=x['messages'],input_ids=x['prompt_ids'],letters=a['letters'],options=a['options']))
        frozen_plan.append(dict(id=pid,split='train',trajectory=x['trajectory'],choice=x['choice'],accepted_mask=x['legal'],
            legal_mass=x['mass'],status=x['history']['status'],on_policy='frozen_joint42_constrained_only',prefix_len=len(prefix)))
        roleids={}
        for c,n in [('plain',tail(name,None)),('neutral',neutral(name,clue)),('privileged',tail(name,clue))]:
            w=y['summaries'][c]
            assert w['suffix']==encode(n)
            assert w['turn_length']==len(prefix)+len(w['suffix']) and w['n']==len(y['correct_ids'])
            assert abs(w['logp_right']-w['logp_wrong']-w['margin'])<1.e-6
            assert abs(w['correct_prob']-(1/(1+math.exp(-w['margin']))))<1.e-6
            roleids[c]=w['suffix']
            checks.append(dict(id=pid,condition=c,input_size=w['turn_length'],targets=w['n'],start=w['turn_length']-1,
                   stop_exclusive=w['turn_length']+w['n']-1,margin=w['margin'],first=w['immediate']))
        assert len(roleids['neutral'])==len(roleids['privileged'])
        labels.append(dict(id=pid,split='train',role=name,clue=clue,suffix=roleids,correct=y['correct'],foil=y['incorrect'],
               correct_ids=y['correct_ids'],foil_ids=y['wrong_ids']))
    release_meta=load(pin(release,root=NEW))
    assert release_meta['code']==sha(HERE/'release_binding.py')
    binder=Binder(package()[1])
    examples=[]
    for i,t in enumerate(rows(pin(release,'train_offers.jsonl',NEW))):
        assert t['split']=='train' and 1<=t['u']<=420
        v=rows(pin(release_meta['version'],'samples.jsonl',NEW))[t['u']-1]
        assert v['u']==t['u'] and v['q']==t['q'] and v['split']=='train'
        assert binder.offer(*key(v)).visible()==t['prompt']
        examples.append(dict(id='train_offer_%02d'%i,split='train',card_prompt=t['prompt']))
    assert len(examples)==73
    dump(folder/'inputs.jsonl',inputs);dump(folder/'trajectories.jsonl',frozen_plan)
    dump(folder/'math_teacher_only.jsonl',labels);dump(folder/'audit_only.jsonl',checks)
    dump(folder/'separate_offer_examples.jsonl',examples)
    text(folder/'README.md',"""# 第三路离线重放材料

这里全是训练侧。不得将整个文件夹拼入输入。所有示例仅供检验数据流。没有经过独立判定的教学动作标签。

- inputs.jsonl 每行 messages 为真正可见的模型输入，input_ids 是已套用聊天模板的版本。字母和合法词元用于约束。id 仅本地连接。6 名学生均取本人的历史。
- trajectories.jsonl 是冻结联合 42 在单次受限生成中产生的 5 个词元。accepted_mask 记录每个位置未受限首选是否也在合法集合，legal_mass 为集合概率质量。不是示范。学生参数一旦有变化，旧轨迹只能用于固定前缀复现或固定稿对照。
- math_teacher_only.jsonl 整个文件只做训练或内部核查。对同一 id 拼 input_ids、trajectory，再拼 suffix 的一种条件即可重放。从 plain、neutral、privileged 三者中只选其一。候选 correct_ids 和 foil_ids 均已有结束词元，候选的先验是对称的。算每条候选整串的条件对数概率之和，候选首词元用前缀最后一个位置的 logit，后续逐位前移。不要把候选真值、提示或得分当作部署输入。
- audit_only.jsonl 给出每条的起止位置、整串分差和分歧处差值。无直接训练监督，未计算梯度。只比较数学偏好，不能说明哪项教学动作更好。
- separate_offer_examples.jsonl 为第一路新发布的 73 个训练侧卡片接口样例。与上述 6 条轨迹属于不同协议，不能按行或按 id 混接。仅有卡片投影，不能凭此编造身份、时间和题号。

只在项目内使用。真实部署拿到个体与时刻后从受信任的第一路包查询，助手不传真实事件号。题目个别数学关系带人工标注成本，覆盖不足可以不引用。训练及评分授权并不随本目录转移。
""")
    files={p.name:sha(p) for p in sorted(folder.iterdir())}
    write(folder/'manifest.json',dict(files=files,base=cfg['revision'],adapter=cfg['adapter'],tokenizer=sha(TOKENIZER),
          shots=6,trace_mode='single',training=False,train_only=True,offer_version=release_meta['release'],api=0))
    assert all(sha(folder/name)==v for name,v in files.items())
    dump(out/'samples.jsonl',checks)
    write(out/'verified.json',dict(train=6,n=len(checks),offers=len(examples),inputs=[teacher,release],manifest=sha(folder/'manifest.json'),
          code=sha(__file__),api=0,updates=0,dev_exported=0))
    print('verified train',len(inputs),'probes',len(checks),'separate offer examples',len(examples))
