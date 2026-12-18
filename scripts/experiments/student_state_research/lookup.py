"""LongTutor read-only evidence lookup. Copy only this module and its verified release files.
No package dependencies, model, training directory, answer key or network access.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from functools import lru_cache
from copy import deepcopy
import hashlib,json,re
VERSION='lt-state-20261218.2'
ITEM_VERSION='lt-static-20261218.2'
TASK='current_error'
CONTENT=frozenset(('课内题型','课内知识点','知识点','题型','拓展思维'))
CHANNELS=('overall','recent3','same_question','same_cluster','full_path','subject_path','operation',
          'same_condition','same_role','same_condition_role','different_condition','different_role','transfer','strict_transfer')
LOCAL=frozenset(CHANNELS[6:])

class StateError(ValueError):
    """An exact join failed or evidence lacked necessary provenance."""
def require(ok,reason):
    if not ok:raise StateError(reason)
def stamp(x):
    if isinstance(x,datetime):value=x
    else:
        require(isinstance(x,str) and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?',x),'timestamp_requires_seconds')
        try:value=datetime.fromisoformat(x)
        except ValueError as e:raise StateError('invalid_timestamp') from e
    require(value.tzinfo is None,'timestamp_scale_mismatch')
    return value.isoformat(timespec='auto')
def key(sample_id,current_question_id,cutoff,task,version):
    require(isinstance(sample_id,str) and sample_id.strip()==sample_id and sample_id,'invalid_sample_id')
    require(type(current_question_id) in (int,str) and re.fullmatch(r'0|[1-9][0-9]*',str(current_question_id)),'invalid_question_id')
    require(task==TASK,'task_mismatch')
    require(version==VERSION,'version_mismatch')
    return sample_id,str(current_question_id),stamp(cutoff),task,version

def compare(a,b):
    """Item-to-item keys. Missing operation/role is never taken as a match or difference."""
    pa=set(a['paths'])&set(b['paths'])
    tags=[]
    if pa:
        tags.append('full_path')
        if any(k.split(' > ')[0] in CONTENT for k in pa):tags.append('subject_path')
    x=a['math'];y=b['math']
    if not x or not y or x['op']!=y['op']:return tags
    tags.append('operation')
    condition=x['condition']==y['condition']
    tags.append('same_condition' if condition else 'different_condition')
    if not x['goal_key'] or not y['goal_key']:return tags
    if x['goal_key']!=y['goal_key']:return tags+['different_role']
    tags.append('same_role')
    if condition:tags.append('same_condition_role')
    if x['context_group']!=y['context_group'] and '其他' not in (x['context_group'],y['context_group']):
        tags.append('transfer')
        if condition:tags.append('strict_transfer')
    return tags

def historical_fact(rows,reason=None):
    grouped=defaultdict(list)
    for x in rows:grouped[x['t']].append(x['correct'])
    a=[sum(xs)/len(xs) for xs in grouped.values()]
    n=len(a);total=sum(a)
    leave=[(total-x)/(n-1) for x in a] if n>1 else []
    support=[x['i'] for x in rows if x['correct']==1]
    counter=[x['i'] for x in rows if x['correct']==0]
    return dict(version=VERSION,visible='own_strictly_before_cutoff',kind='descriptive_history',n_events=len(rows),
       n_questions=len({x['q'] for x in rows}),n_clusters=len({x['cluster'] for x in rows}),n_batches=n,
       first_time=min(grouped) if n else None,last_time=max(grouped) if n else None,
       n_correct=len(support),n_missed=len(counter),event_correct_rate=len(support)/len(rows) if n else None,
       batch_correct_rate=total/n if n else None,support_i=support,counter_i=counter,
       uncertainty={'kind':'leave_one_batch_out_range','range':[min(leave),max(leave)] if leave else None,
            'missing_reason':None if leave else 'fewer_than_two_batches','population_interval':None},
       missing_reason=None if n else (reason or 'no_prior_match'))

def build_state(sample_id,current_question_id,cutoff,history,items,task=TASK,version=VERSION):
    """Build from the full original prefix. History uses sample_id, i, pos, t, q and correct (0/1).
    Filter time before accessing response or item. First/retry is recomputed from the supplied prefix.
    """
    sid,q,ts,_,_=key(sample_id,current_question_id,cutoff,task,version)
    require(q in items,'question_outside_catalog')
    target=items[q];require(target['version']==ITEM_VERSION and target['question_id']==q,'catalog_version_or_key')
    taken=[]
    for r in history:
        require(r.get('sample_id')==sid,'foreign_event')
        t=stamp(r.get('t'))
        if t>=ts:continue
        require(type(r.get('i'))==int and r['i']>=0 and type(r.get('pos'))==int and r['pos']>=1,'invalid_event_index')
        require(type(r.get('correct'))==int and r['correct'] in (0,1),'response_unavailable')
        hq=str(r.get('q'));require(hq in items,'unknown_history_question')
        it=items[hq];require(it['version']==ITEM_VERSION and it['question_id']==hq,'history_catalog_version_or_key')
        taken.append(dict(i=r['i'],pos=r['pos'],q=hq,t=t,correct=r['correct'],cluster=it['cluster']))
    taken.sort(key=lambda x:x['pos'])
    require([x['pos'] for x in taken]==list(range(1,len(taken)+1)),'incomplete_prefix')
    require(len({x['i'] for x in taken})==len(taken),'duplicate_event')
    require(all(a['t']<=b['t'] for a,b in zip(taken,taken[1:])),'history_order')
    seen={};by=defaultdict(list);outcomes=defaultdict(set)
    for x in taken:
        h=x['q'];it=items[h];k=x['i'];outcomes[h].add(x['correct'])
        x['first']=h not in seen;seen.setdefault(h,k)
        x['first_i']=seen[h]
        match=[]
        if h==q:match+=['same_question']
        if it['cluster']==target['cluster']:match+=['same_cluster']
        elif x['first']:match+=compare(target,it)
        if x['first']:match+=['overall']
        x['relations']=match
        for rel in match:by[rel].append(x)
    latest=sorted(set(x['t'] for x in by['overall']))[-3:]
    for x in by['overall']:
        if x['t'] in latest:
            x['relations'].append('recent3');by['recent3'].append(x)
    hist_with_op=sum(items[x['q']]['math'] is not None for x in by['overall'] if x['cluster']!=target['cluster'])
    def missing(channel):
        if channel in LOCAL:
            if not target['math']:return 'target_math_unknown'
            if channel in ('same_role','same_condition_role','different_role','transfer','strict_transfer') and not target['math']['goal_key']:
                return 'multi_target_not_single_role'
            if channel in ('transfer','strict_transfer') and target['math']['context_group']=='其他':return 'context_not_grouped'
            if not hist_with_op:return 'no_coded_different_cluster'
        if not taken:return 'no_earlier_batch'
        return 'no_prior_match'
    conflicts=[dict(question_id=h,events=[z['i'] for z in taken if z['q']==h]) for h in outcomes if len(outcomes[h])==2]
    return dict(sample_id=sid,current_question_id=q,cutoff=ts,task=task,version=version,item_version=ITEM_VERSION,
        visible='own_prefix_t_lt_cutoff_and_static_items',prefix_size=len(taken),coded_different_cluster=hist_with_op,
        channels={ch:historical_fact(by[ch],missing(ch)) for ch in CHANNELS},opposing_retries=conflicts,
        unsupported={'individual_cause':None,'future_error_probability':None,'step_mastery':None,
                     'missing_reason':'not_validated_for_current_error'},
        evidence=taken)

def digest(file):
    h=hashlib.sha256()
    with Path(file).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

class Store:
    def __init__(self,directory=None):
        self.home=Path(directory or Path(__file__).parent)
        manifest=json.loads((self.home/'manifest.json').read_text('utf8'))
        require(manifest['version']==VERSION and manifest['item_version']==ITEM_VERSION,'package_version')
        for name in ('items.jsonl','skills.json','states.jsonl','index.jsonl','lookup.py'):
            require(digest(self.home/name)==manifest['sha256'][name],'digest_mismatch_'+name)
        self.items={}
        with (self.home/'items.jsonl').open('rb') as f:
            for line in f:
                row=json.loads(line)
                require(row['version']==ITEM_VERSION,'catalog_version')
                self.items[row['question_id']]=row
        self.index={}
        with (self.home/'index.jsonl').open('rb') as f:
            for line in f:
                v=json.loads(line)
                k=key(*(v[name] for name in ('sample_id','current_question_id','cutoff','task','version')))
                require(k not in self.index,'duplicate_key')
                self.index[k]=(v['offset'],v['length'],v['digest'])
        require(len(self.items)==manifest['items'] and len(self.index)==manifest['states'],'inventory_mismatch')
    def get_state(self,sample_id,current_question_id,cutoff,task=TASK,version=VERSION):
        k=key(sample_id,current_question_id,cutoff,task,version)
        require(k in self.index,'no_exact_sample_question_cutoff')
        offset,length,expected=self.index[k]
        with (self.home/'states.jsonl').open('rb') as f:
            f.seek(offset);line=f.read(length)
        require(hashlib.sha256(line).hexdigest()==expected,'row_digest')
        x=json.loads(line)
        require(k==(x['sample_id'],x['current_question_id'],x['cutoff'],x['task'],x['version']),'row_mismatch')
        require(x['item_version']==ITEM_VERSION,'item_version_mismatch')
        return x
    def get_item(self,question_id):
        require(str(question_id) in self.items,'question_outside_catalog')
        return deepcopy(self.items[str(question_id)])
    def replay(self,sample_id,current_question_id,cutoff,history,task=TASK,version=VERSION):
        """Verified replay for a frozen key. The stored response never substitutes for reconstruction."""
        expected=self.get_state(sample_id,current_question_id,cutoff,task,version)
        rebuilt=build_state(sample_id,current_question_id,cutoff,history,self.items,task,version)
        require(rebuilt['prefix_size']==expected['prefix_size'],'prefix_length_mismatch')
        require(rebuilt['evidence']==expected['evidence'],'prefix_content_mismatch')
        require(rebuilt==expected,'replay_mismatch')
        return rebuilt
    def facts(self,sample_id,current_question_id,cutoff,channels=('overall','recent3'),task=TASK,version=VERSION):
        """Return only descriptive values. Keep joins and evidence pointers in the harness."""
        require(isinstance(channels,(tuple,list)) and channels and all(k in CHANNELS for k in channels),'no_such_channel')
        require(len(set(channels))==len(channels),'duplicate_channel')
        state=self.get_state(sample_id,current_question_id,cutoff,task,version)
        keys=('kind','n_events','n_questions','n_clusters','n_batches','n_correct','n_missed','event_correct_rate',
              'batch_correct_rate','uncertainty','missing_reason')
        return {k:{item:state['channels'][k][item] for item in keys} for k in channels}
    def resolve(self,sample_id,current_question_id,cutoff,event_index,channel='overall',task=TASK,version=VERSION):
        s=self.get_state(sample_id,current_question_id,cutoff,task,version)
        require(channel in s['channels'],'no_such_channel')
        require(type(event_index)==int,'invalid_event_index')
        for x in s['evidence']:
            if x['i']==event_index and channel in x['relations']:
                return x
        raise StateError('event_outside_channel_or_prefix')

@lru_cache(maxsize=2)
def opened(directory=None):return Store(directory)
def get_state(sample_id,current_question_id,cutoff,task=TASK,version=VERSION,*,directory=None):
    return opened(directory).get_state(sample_id,current_question_id,cutoff,task,version)
def facts(sample_id,current_question_id,cutoff,channels=('overall','recent3'),task=TASK,version=VERSION,*,directory=None):
    return opened(directory).facts(sample_id,current_question_id,cutoff,channels,task,version)
def get_item(question_id,*,directory=None):
    return opened(directory).get_item(question_id)
def resolve(sample_id,current_question_id,cutoff,event_index,channel='overall',task=TASK,version=VERSION,*,directory=None):
    return opened(directory).resolve(sample_id,current_question_id,cutoff,event_index,channel,task,version)
