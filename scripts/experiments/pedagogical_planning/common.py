"""Track 2 local paths, immutable inputs and independent CPU runs."""
from pathlib import Path
import sys,os,re,json,hashlib,datetime,shutil
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
O=PROJECT/'outputs/pa_opsd'
F=O/'error_followup_20261218_r1'
SRC=PROJECT/'scripts/experiments/study_cards/error_followup'
S=O/'step_state_20261218_r1'
ORIGINAL=O/'grounded_opd_bupt_20261215_r1/uniform'
C=F/'choices03'
NEW=O/'pedagogical_planning/decision_20261218_r1'
STATE=O/'student_state_research/20261218_r1'
BUNDLE=O/'longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle'
TOKENIZER=PROJECT/'.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json'
PLAN=F/'生成中预锁定的分析口径.md'
POLICY=F/'两种帮助程度约定.md'
AUTH=F/'本轮评分约定.md'
CONTROL=F/'动作控制约定.md'
SOURCE_ID='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
SLOTS=F/'content01'
ARMS=['original','ask','hint']
RULES=['total','own','other']
ALL=ARMS+RULES
FIELDS=['history_score','strategy_score','coherence_score','comprehension_score','overall_score','four_mean']
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return Path(p).read_text('utf8')
def load(p):return json.loads(read(p))
def rows(p):
    with Path(p).open(encoding='utf8') as f:return [json.loads(t) for t in f]
def write(p,data):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
def dump(p,data):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:
        for t in data:print(json.dumps(t,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
def text(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:f.write(x)
def pin(stage,field='verified.json',root=F):
    assert re.fullmatch('[a-z0-9_]+',stage)
    d=root/stage
    status=load(d/'status.json')
    assert status['status']=='done'
    assert sha(d/field)==status['files'][field],(stage,field)
    return d/field
def legacy(stage,field):
    assert re.fullmatch('[a-z0-9_]+',stage) and load(F/stage/'status.json')['status']=='done'
    return F/stage/field
def frozen():
    cfg=load(C/'config.json')
    assert cfg['plan']==sha(POLICY) and cfg['revision']==sha(F/'指令修订.md')
    assert all(sha(C/name)==v for name,v in cfg['files'].items())
    assert all(sha(O/name)==v for name,v in cfg['sources'].items())
    old=load(F/'choices02/config.json')
    assert all(old['files'][a]==cfg['files'][a] for a in ('dev.jsonl','pilot.jsonl','dev_policy.jsonl','pilot_policy.jsonl','samples.jsonl'))
    people=rows(C/'dev_policy.jsonl')
    audit=[t for t in rows(legacy('policy_check01','samples.jsonl')) if t['stage']=='dev']
    items={x['q']:x for x in rows(F/'routes01/items.jsonl')}
    assert len(audit)==len(people)==140
    for c,a in zip(people,audit,strict=True):
        assert (a['u'],a['q'],a['choice'])==(c['u'],c['q'],c['choice'])
        c['strict']=not a['tie']
        c['cluster']=items[c['q']]['cluster']
        c['image']=bool(items[c['q']]['image'])
    assert sum(t['strict'] for t in people)==68
    assert [sum(t['choice'][r]!=t['choice']['own'] for t in people) for r in ['total','other']]==[21,28]
    return people
def groups(data):
    z={'all':data,'strict':[x for x in data if x['strict']]}
    for k in ('total','other'):
        g=[x for x in data if x['choice'][k]!=x['choice']['own']]
        z['switch_'+k]=g
        z['strict_switch_'+k]=[x for x in g if x['strict']]
    return z
def model_data():
    x=rows(ORIGINAL/'generate/responses.jsonl')
    assert sha(ORIGINAL/'generate/responses.jsonl')==load(ORIGINAL/'verified.json')['sha256']
    return x
def assign(t,a):
    return a if a in ARMS else t['choice'][a]
def public_ids(tok,chat):
    template=''.join('<|im_start|>'+z['role']+'\n'+z['content']+'<|im_end|>\n' for z in chat)+'<|im_start|>assistant\n'
    return tok.encode(template,add_special_tokens=False).ids
